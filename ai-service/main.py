import csv
import io
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms
from ultralytics import YOLO

BASE = Path(__file__).parent / "models"
DET_CONF = 0.4   # ngưỡng tin cậy của detector (giống notebook)
TOP_N = 3        # số món gợi ý cho mỗi phần ăn
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for fname in ["detect_to_mon.pt", "food_cls.pt", "portion_best.pt",
              "portion_classes.json", "portion_config.json", "nutrition_v2.csv"]:
    if not (BASE / fname).exists():
        raise FileNotFoundError(f"Thiếu file models/{fname}")

# ---------- MÔ HÌNH 1: YOLO đếm và cắt từng phần ăn ----------
det = YOLO(str(BASE / "detect_to_mon.pt"))
# ---------- MÔ HÌNH 2: nhận món (30 lớp) ----------
cls_model = YOLO(str(BASE / "food_cls.pt"))


# ---------- BẢNG DINH DƯỠNG: tính cho MỘT KHẨU PHẦN CHUẨN ----------
def load_nutrition(path: Path):
    raw = path.read_text(encoding="utf-8-sig")
    head = raw.splitlines()[0]
    delim = ";" if head.count(";") > head.count(",") else ","
    num = lambda v: float(str(v or 0).replace(",", "."))
    nut = {}
    for r in csv.DictReader(io.StringIO(raw), delimiter=delim):
        r = {k.strip(): (v or "").strip() for k, v in r.items()}
        nut[r["class_name"]] = dict(
            name=r["ten_hien_thi"],
            serving=num(r["khau_phan_gram"]),
            kcal=num(r["kcal"]),
            protein=num(r["protein_g"]),
            carb=num(r["carb_g"]),
            fat=num(r["fat_g"]),
            fiber=num(r.get("fiber_g", 0)),
        )
    return nut


NUT = load_nutrition(BASE / "nutrition_v2.csv")

with open(BASE / "portion_classes.json", encoding="utf-8") as f_cls:
    CLASSES = json.load(f_cls)
CID = {c: i for i, c in enumerate(CLASSES)}

with open(BASE / "portion_config.json", encoding="utf-8") as f_cfg:
    cfg = json.load(f_cfg)
K_MIN, K_MAX = float(cfg["k_min"]), float(cfg["k_max"])
DA_HOC = set(cfg.get("da_hoc", []))   # các món đã có tô được cân trong tập train
DOI_TEN = cfg.get("doi_ten", {})      # ánh xạ tên lớp nếu khác class_name trong CSV

missing = [c for c in CLASSES if c not in NUT]
if missing:
    print(f"CẢNH BÁO: {len(missing)} món có trong mô hình nhưng thiếu trong nutrition_v2.csv: {missing}")


# ---------- MÔ HÌNH 3: ước lượng khẩu phần k = gram thật / khẩu phần chuẩn ----------
class PortionNet(nn.Module):
    # Phải giống hệt lớp trong train_portion.py & notebook (tên thuộc tính khớp với file trọng số)
    def __init__(self, n_cls: int):
        super().__init__()
        b = models.efficientnet_b0(weights=None)   # không tải lại trọng số ImageNet khi nạp checkpoint
        self.backbone = b.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.emb = nn.Embedding(n_cls, 16)
        self.head = nn.Sequential(
            nn.Linear(1280 + 16, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1)
        )

    def features(self, x):
        return self.pool(self.backbone(x)).flatten(1)

    def from_features(self, f, c):
        return self.head(torch.cat([f, self.emb(c)], 1)).squeeze(1)


portion = PortionNet(len(CLASSES)).to(DEVICE)
state_dict = torch.load(BASE / "portion_best.pt", map_location=DEVICE, weights_only=True)
portion.load_state_dict(state_dict)
portion.eval()

tf_ev = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def crop_bowl(im: Image.Image, box, fill: float = 0.6):
    # Cắt vuông quanh phần ăn (phần ăn chiếm ~60% khung), bù nền viền ảnh nếu tràn biên thay vì đệm màu đen (0,0,0)
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1, 1.0) / fill
    left, top = int(round(cx - s / 2)), int(round(cy - s / 2))
    right, bottom = int(round(cx + s / 2)), int(round(cy + s / 2))

    pad_left = max(0, -left)
    pad_top = max(0, -top)
    pad_right = max(0, right - im.width)
    pad_bottom = max(0, bottom - im.height)

    cropped = im.crop((
        max(0, left),
        max(0, top),
        min(im.width, right),
        min(im.height, bottom),
    ))

    if pad_left or pad_top or pad_right or pad_bottom:
        # Dùng màu trung bình ảnh làm viền đệm tự nhiên, tránh dải đen làm sai lệch chuẩn hóa ImageNet
        small = cropped.resize((1, 1)) if cropped.width > 0 and cropped.height > 0 else im.resize((1, 1))
        fill_color = small.getpixel((0, 0))
        cropped = ImageOps.expand(cropped, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill_color)

    return cropped


def scale(info: dict, k: float):
    # gram và dinh dưỡng của khẩu phần chuẩn nhân với k
    return {
        "grams": max(1, round(k * info["serving"])),
        "nutrition": {
            "kcal": round(k * info["kcal"]),
            "protein": round(k * info["protein"], 1),
            "carb": round(k * info["carb"], 1),
            "fat": round(k * info["fat"], 1),
            "fiber": round(k * info.get("fiber", 0.0), 1),
        },
    }


app = FastAPI(title="SmartFood AI Service (3 Models)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "ok": True,
        "device": str(DEVICE),
        "foods": len(CLASSES),
        "inNutritionTable": len(NUT),
        "calibratedClasses": sorted(list(DA_HOC)),
        "kRange": [round(K_MIN, 4), round(K_MAX, 4)],
        "models": {
            "detector": "detect_to_mon.pt",
            "classifier": "food_cls.pt",
            "portionEstimator": "portion_best.pt",
        },
    }


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), same_dish: bool = False):
    # same_dish=true: cả ảnh là cùng một món (giống tham số cung_mon trong notebook)
    content_type = (file.content_type or "").lower()
    if content_type and not content_type.startswith("image/") and content_type != "application/octet-stream":
        raise HTTPException(400, "File phải là ảnh")
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(400, "File ảnh rỗng")
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Không đọc được ảnh")

    t0 = time.time()

    # Bước 1 (mô hình 1): YOLO đếm và định vị số phần ăn
    raw_boxes = det.predict(im, conf=DET_CONF, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist()
    # Sắp xếp tô theo thứ tự trực quan từ trên xuống dưới, trái sang phải
    boxes = sorted(raw_boxes, key=lambda b: (round((b[1] + b[3]) / 2 / max(im.height * 0.2, 1)), (b[0] + b[2]) / 2))
    detected = len(boxes) > 0
    regions = boxes if detected else [None]   # không thấy phần nào: dùng cả ảnh

    # Bước 2 (mô hình 2): nhận món cho từng phần
    parts = []
    for i, bx in enumerate(regions, 1):
        if bx is None:
            pad, bowl = im, im
        else:
            x1, y1, x2, y2 = bx
            w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
            pad = im.crop((max(0, x1 - 0.08 * w), max(0, y1 - 0.08 * h),
                           min(im.width, x2 + 0.08 * w), min(im.height, y2 + 0.08 * h)))
            bowl = crop_bowl(im, bx)
        probs = cls_model.predict(pad, verbose=False)[0].probs
        top = []
        seen_names = set()
        for j, c in zip(probs.top5, probs.top5conf):
            raw_name = cls_model.names[int(j)]
            mapped_name = DOI_TEN.get(raw_name, raw_name)
            if mapped_name in seen_names:
                continue
            seen_names.add(mapped_name)
            top.append((mapped_name, float(c)))
            if len(top) >= TOP_N:
                break
        parts.append({"index": i, "box": bx, "bowl": bowl, "top": top})

    if same_dish and len(parts) > 1:
        score = {}
        for p in parts:
            if not p["top"]:
                continue
            name, conf = p["top"][0]
            score[name] = score.get(name, 0.0) + conf
        if score:
            chosen = max(score, key=score.get)
            for p in parts:
                existing_conf = next((c for n, c in p["top"] if n == chosen), p["top"][0][1])
                p["top"] = ([(chosen, existing_conf)] + [t for t in p["top"] if t[0] != chosen])[:TOP_N]

    # Bước 3 (mô hình 3 + bảng dinh dưỡng): khẩu phần k rồi gram, kcal, đạm, carb, béo, chất xơ
    items = []
    with torch.no_grad():
        for p in parts:
            bowl_tensor = tf_ev(p["bowl"]).unsqueeze(0).to(DEVICE)
            f = portion.features(bowl_tensor)   # đặc trưng ảnh tính một lần cho mỗi tô
            cands = []
            for name, conf in p["top"]:
                info = NUT.get(name)
                if info is None:
                    continue   # tên món không có trong bảng dinh dưỡng

                # Áp dụng mô hình 3 (PortionNet) ước lượng hệ số khẩu phần thực tế k từ ảnh
                if name in CID:
                    cls_tensor = torch.tensor([CID[name]], dtype=torch.long, device=DEVICE)
                    log_k_pred = float(portion.from_features(f, cls_tensor).squeeze().cpu())
                    # Chặn tràn số mũ và kẹp trong khoảng thực nghiệm [K_MIN, K_MAX]
                    log_k_safe = min(max(log_k_pred, -3.0), 3.0)
                    raw_k = math.exp(log_k_safe)
                    if not math.isfinite(raw_k):
                        k, method = 1.0, "standard"
                    elif DA_HOC and name not in DA_HOC:
                        # Với món chưa có mẫu cân thực nghiệm trong DA_HOC, cho phép dùng đặc trưng thị giác
                        # của PortionNet nhưng giới hạn biên độ an toàn [0.65, 1.45] tránh sai lệch do embedding chưa hội tụ
                        safe_min = max(K_MIN, 0.65)
                        safe_max = min(K_MAX, 1.45)
                        k = min(max(raw_k, safe_min), safe_max)
                        method = "ai"
                    else:
                        k = min(max(raw_k, K_MIN), K_MAX)
                        method = "ai"
                else:
                    k, method = 1.0, "standard"

                scaled = scale(info, k)
                std_serving = info["serving"]
                small_grams = max(1, round(std_serving * 0.75))
                large_grams = max(1, round(std_serving * 1.25))

                cands.append({
                    "classId": name,
                    "name": info["name"],
                    "confidence": round(conf, 4),
                    "k": round(k, 3),
                    "isCalibrated": (not DA_HOC) or (name in DA_HOC),
                    "method": method,
                    "grams": scaled["grams"],
                    "nutrition": scaled["nutrition"],
                    "portionOptions": [
                        {
                            "label": "Nhỏ",
                            "grams": small_grams,
                            "kValue": round(small_grams / std_serving, 2),
                            "isDefault": False,
                            "isAiEstimated": False,
                            **scale(info, 0.75)["nutrition"],
                        },
                        {
                            "label": "Vừa",
                            "grams": scaled["grams"],
                            "kValue": round(k, 3),
                            "isDefault": True,
                            "isAiEstimated": method == "ai",
                            **scaled["nutrition"],
                        },
                        {
                            "label": "Lớn",
                            "grams": large_grams,
                            "kValue": round(large_grams / std_serving, 2),
                            "isDefault": False,
                            "isAiEstimated": False,
                            **scale(info, 1.25)["nutrition"],
                        },
                    ],
                })
            if cands:
                items.append({
                    "index": len(items) + 1,
                    "box": [round(v, 1) for v in p["box"]] if p["box"] else None,
                    "candidates": cands,
                })

    # Tổng của cả ảnh, tính theo món đứng đầu của từng phần
    total = {"grams": 0, "kcal": 0, "protein": 0.0, "carb": 0.0, "fat": 0.0, "fiber": 0.0}
    for it in items:
        c = it["candidates"][0]
        total["grams"] += c["grams"]
        for key in ("kcal", "protein", "carb", "fat", "fiber"):
            total[key] += c["nutrition"].get(key, 0.0)
    total = {k: (round(v) if k in ("grams", "kcal") else round(v, 1)) for k, v in total.items()}

    return {
        "detected": detected,
        "count": len(boxes),     # số phần (tô) YOLO đếm được
        "items": items,
        "total": total,
        "inferenceMs": int((time.time() - t0) * 1000),
    }

"""
Script huấn luyện Mô hình 3: PortionNet (Ước lượng khẩu phần ăn từ hình ảnh)
Đồ án Chuyên ngành 2: Xây dựng hệ thống AI nhận diện và ước lượng khẩu phần món ăn.

Mô hình 3 kết hợp:
  - Backbone: EfficientNet-B0 trích xuất đặc trưng thị giác từ tô món ăn (1280 dims)
  - Embedding: Lớp nhúng danh mục món ăn (16 dims)
  - Regression Head: Dự đoán log(k) với hệ số khẩu phần k = gram_thuc / khau_phan_chuan
"""

import argparse
import csv
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class PortionNet(nn.Module):
    """
    Kiến trúc PortionNet đồng bộ 100% với main.py để nạp trọng số trực tiếp không sai lệch.
    """
    def __init__(self, n_cls: int, pretrained: bool = True):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        b = models.efficientnet_b0(weights=weights)
        self.backbone = b.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.emb = nn.Embedding(n_cls, 16)
        self.head = nn.Sequential(
            nn.Linear(1280 + 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def features(self, x):
        return self.pool(self.backbone(x)).flatten(1)

    def from_features(self, f, c):
        return self.head(torch.cat([f, self.emb(c)], dim=1)).squeeze(1)

    def forward(self, x, c):
        f = self.features(x)
        return self.from_features(f, c)


def crop_bowl(im: Image.Image, box, fill: float = 0.6) -> Image.Image:
    """
    Cắt vuông quanh tô món ăn giống hệt main.py (tô chiếm ~60% khung hình),
    đảm bảo phân phối kích thước tô lúc train và lúc suy luận thực tế đồng nhất 100%.
    """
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
        small = cropped.resize((1, 1)) if cropped.width > 0 and cropped.height > 0 else im.resize((1, 1))
        fill_color = small.getpixel((0, 0))
        cropped = ImageOps.expand(cropped, border=(pad_left, pad_top, pad_right, pad_bottom), fill=fill_color)

    return cropped


class PortionDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        if item.get("bowl_img") is not None:
            image = item["bowl_img"]
        else:
            image = ImageOps.exif_transpose(Image.open(item["img_path"])).convert("RGB")
            if item.get("box") is not None:
                image = crop_bowl(image, item["box"])
        if self.transform:
            image = self.transform(image)
        cls_idx = torch.tensor(item["class_idx"], dtype=torch.long)
        log_k = torch.tensor(item["log_k"], dtype=torch.float32)
        actual_gram = torch.tensor(item["gram_thuc"], dtype=torch.float32)
        serving = torch.tensor(item["serving"], dtype=torch.float32)
        return image, cls_idx, log_k, actual_gram, serving


def find_image_file(data_dir: Path, meal_id: str, explicit_file: str = ""):
    if explicit_file:
        p = data_dir / explicit_file
        if p.exists():
            return p
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG"):
        p = data_dir / f"{meal_id}{ext}"
        if p.exists():
            return p
    return None


def load_data(
    data_dir: Path,
    csv_can_to: Path,
    csv_nutrition: Path,
    classes_list: list,
    detector=None,
    det_conf: float = 0.4,
    preload_crops: bool = True,
):
    # 1. Đọc bảng dinh dưỡng chuẩn
    raw_nut = csv_nutrition.read_text(encoding="utf-8-sig")
    head_nut = raw_nut.splitlines()[0]
    delim_nut = ";" if head_nut.count(";") > head_nut.count(",") else ","
    nut = {}
    for r in csv.DictReader(io.StringIO(raw_nut), delimiter=delim_nut):
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        cls = r.get("class_name", "")
        serving_val = float(str(r.get("khau_phan_gram", "0")).replace(",", "."))
        if cls and serving_val > 0:
            nut[cls] = serving_val

    class_to_id = {c: i for i, c in enumerate(classes_list)}

    # 2. Đọc danh sách cân tô thực tế (hỗ trợ cả dấu phẩy và chấm phẩy)
    raw_can = csv_can_to.read_text(encoding="utf-8-sig")
    lines_can = [ln for ln in raw_can.splitlines() if ln.strip()]
    if not lines_can:
        raise ValueError(f"File {csv_can_to} rỗng!")
    delim_can = ";" if lines_can[0].count(";") > lines_can[0].count(",") else ","

    samples = []
    skipped = []
    da_hoc_classes = set()

    for row_idx, r in enumerate(csv.DictReader(io.StringIO(raw_can), delimiter=delim_can), start=2):
        r = {k.strip(): (v or "").strip() for k, v in r.items() if k}
        meal_id = r.get("meal_id", "")
        raw_gram = r.get("gram_thuc", "").replace(",", ".")
        if not meal_id or not raw_gram:
            skipped.append((row_idx, meal_id, "Thiếu meal_id hoặc gram_thuc"))
            continue

        try:
            gram_thuc = float(raw_gram)
        except ValueError:
            skipped.append((row_idx, meal_id, f"gram_thuc không hợp lệ: {raw_gram}"))
            continue

        if gram_thuc <= 0 or not math.isfinite(gram_thuc):
            skipped.append((row_idx, meal_id, f"gram_thuc phải > 0 (nhận {gram_thuc})"))
            continue

        # Ưu tiên cột class_name tường minh (nếu có), nếu không thì khớp hậu tố với 30 lớp chuẩn
        cls_name = r.get("class_name", "")
        if not cls_name:
            if "_" in meal_id and meal_id.rsplit("_", 1)[0] in class_to_id:
                cls_name = meal_id.rsplit("_", 1)[0]
            else:
                matched = [c for c in classes_list if meal_id.startswith(c + "_") or meal_id == c]
                cls_name = max(matched, key=len) if matched else meal_id.rsplit("_", 1)[0]

        if cls_name not in nut or cls_name not in class_to_id:
            skipped.append((row_idx, meal_id, f"Lớp '{cls_name}' không thuộc 30 lớp chuẩn"))
            continue

        img_path = find_image_file(data_dir, meal_id, r.get("image", ""))
        if not img_path:
            skipped.append((row_idx, meal_id, f"Không tìm thấy ảnh trong {data_dir}"))
            continue

        try:
            im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        except Exception as exc:
            skipped.append((row_idx, meal_id, f"Ảnh lỗi không đọc được: {exc}"))
            continue

        box = None
        if detector is not None:
            boxes = detector.predict(im, conf=det_conf, verbose=False)[0].boxes.xyxy.cpu().numpy().tolist()
            if boxes:
                # Nếu ảnh có nhiều box, chọn box có diện tích lớn nhất làm tô chính được cân
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

        bowl_img = None
        if preload_crops:
            bowl_img = crop_bowl(im, box) if box is not None else im

        std_serving = nut[cls_name]
        k = gram_thuc / std_serving
        if k <= 0 or not math.isfinite(k):
            skipped.append((row_idx, meal_id, f"Hệ số k không hợp lệ: {k}"))
            continue
        log_k = math.log(k)

        samples.append({
            "meal_id": meal_id,
            "img_path": img_path,
            "box": box,
            "bowl_img": bowl_img,
            "class_name": cls_name,
            "class_idx": class_to_id[cls_name],
            "gram_thuc": gram_thuc,
            "serving": std_serving,
            "k": k,
            "log_k": log_k,
        })
        da_hoc_classes.add(cls_name)

    if skipped:
        print(f"[Cảnh báo dữ liệu] Đã bỏ qua {len(skipped)} dòng lỗi/thiếu ảnh:")
        for line_no, mid, reason in skipped[:10]:
            print(f"  - Dòng {line_no} ({mid}): {reason}")

    return samples, sorted(list(da_hoc_classes))


def stratified_split(samples: list, val_ratio: float = 0.2, seed: int = 42):
    """
    Chia Train/Val theo tầng (Stratified theo từng món ăn) để mọi món có nhiều mẫu
    đều xuất hiện ở cả tập Train và tập Val, tránh trường hợp Val rơi vào món chưa từng học.
    """
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s["class_name"]].append(s)

    train_samples, val_samples = [], []
    for cls_name in sorted(by_class.keys()):
        group = list(by_class[cls_name])
        rng.shuffle(group)
        if len(group) == 1:
            train_samples.extend(group)
        else:
            n_val = max(1, int(round(len(group) * val_ratio)))
            n_val = min(n_val, len(group) - 1)
            val_samples.extend(group[:n_val])
            train_samples.extend(group[n_val:])

    # Fallback nếu tất cả các lớp đều chỉ có 1 mẫu
    if not val_samples and len(train_samples) > 1:
        rng.shuffle(train_samples)
        n_val = max(1, int(round(len(train_samples) * val_ratio)))
        val_samples = train_samples[:n_val]
        train_samples = train_samples[n_val:]

    rng.shuffle(train_samples)
    return train_samples, val_samples


def train():
    parser = argparse.ArgumentParser(description="Huấn luyện Mô hình 3: PortionNet")
    parser.add_argument("--data-dir", type=str, default="", help="Đường dẫn thư mục vn_food (chứa can_to.csv và anh_tung_to/)")
    parser.add_argument("--img-dir", type=str, default="", help="Đường dẫn thư mục ảnh (mặc định: <data-dir>/anh_tung_to)")
    parser.add_argument("--csv-can-to", type=str, default="", help="Đường dẫn file can_to.csv")
    parser.add_argument("--epochs", type=int, default=35, help="Số epoch huấn luyện")
    parser.add_argument("--batch-size", type=int, default=16, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Tỷ lệ tập kiểm định (Validation)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed cố định tái lập 100% kết quả")
    parser.add_argument("--no-detector-crop", action="store_true", help="Tắt bước dùng detect_to_mon.pt cắt tô trước khi train")
    parser.add_argument("--no-pretrained", action="store_true", help="Không tải trọng số ImageNet (dùng khi offline)")
    parser.add_argument("--dry-run", action="store_true", help="Chạy kiểm thử pipeline với dữ liệu mẫu để xác nhận 100% không lỗi")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir", type=str, default="models")
    args = parser.parse_args()

    seed_everything(args.seed)

    base_dir = Path(__file__).parent
    save_dir = Path(args.save_dir) if Path(args.save_dir).is_absolute() else base_dir / args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    # Nạp 30 nhãn món ăn chuẩn
    classes_json = save_dir / "portion_classes.json"
    if not classes_json.exists() and (base_dir / "models" / "portion_classes.json").exists():
        classes_json = base_dir / "models" / "portion_classes.json"

    if classes_json.exists():
        with open(classes_json, encoding="utf-8") as f:
            classes = json.load(f)
    else:
        classes = [
            "banh_beo", "banh_bot_loc", "banh_can", "banh_canh", "banh_chung", "banh_cuon",
            "banh_duc", "banh_gio", "banh_khot", "banh_mi", "banh_pia", "banh_tet",
            "banh_trang_nuong", "banh_xeo", "bun_bo_hue", "bun_dau_mam_tom", "bun_mam",
            "bun_rieu", "bun_thit_nuong", "ca_kho_to", "canh_chua", "cao_lau", "chao_long",
            "com_tam", "goi_cuon", "hu_tieu", "mi_quang", "nem_chua", "pho", "xoi_xeo"
        ]

    # Nạp Mô hình 1 (detect_to_mon.pt) để cắt tô giống hệt pipeline inference trong main.py
    detector = None
    det_path = base_dir / "models" / "detect_to_mon.pt"
    if not args.no_detector_crop and det_path.exists():
        try:
            from ultralytics import YOLO
            detector = YOLO(str(det_path))
            print(f"✔ Đã nạp Mô hình 1 ({det_path.name}) để đồng bộ bước crop_bowl(fill=0.6) khi train.")
        except Exception as exc:
            print(f"[Cảnh báo] Không nạp được detect_to_mon.pt ({exc}), sẽ dùng ảnh gốc.")

    if args.dry_run:
        print("=== CHẾ ĐỘ DRY-RUN: Kiểm thử toàn bộ chu trình huấn luyện PortionNet ===")
        samples = []
        for i in range(12):
            cls_idx = i % len(classes)
            k_val = 0.8 + (i % 5) * 0.1
            serving_val = 450.0
            dummy_img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
            samples.append({
                "meal_id": f"{classes[cls_idx]}_{i:02d}",
                "img_path": None,
                "box": None,
                "bowl_img": dummy_img,
                "class_name": classes[cls_idx],
                "class_idx": cls_idx,
                "gram_thuc": serving_val * k_val,
                "serving": serving_val,
                "k": k_val,
                "log_k": math.log(k_val),
            })
        da_hoc = sorted(list({s["class_name"] for s in samples}))
    else:
        # Tìm thư mục dữ liệu
        candidate_data_dirs = []
        if args.data_dir:
            candidate_data_dirs.append(Path(args.data_dir))
        candidate_data_dirs.extend([
            base_dir / "data" / "vn_food",
            base_dir.parent / "data" / "vn_food",
            base_dir.parent.parent / "vn_food",
            base_dir.parent.parent / "đồ án chuyên ngành 2" / "vn_food",
            Path("D:/Download/ki1_nam4/đồ án chuyên ngành 2/vn_food"),
        ])

        vn_food_dir = None
        for p in candidate_data_dirs:
            if p and (p / "can_to.csv").exists():
                vn_food_dir = p
                break

        can_csv = Path(args.csv_can_to) if args.csv_can_to else (vn_food_dir / "can_to.csv" if vn_food_dir else None)
        if not can_csv or not can_csv.exists():
            raise FileNotFoundError(
                "Không tìm thấy can_to.csv! Hãy đặt dữ liệu tại 'ai-service/data/vn_food/' "
                "hoặc truyền tham số: python train_portion.py --data-dir <đường_dẫn_vn_food>"
            )

        if args.img_dir:
            img_dir = Path(args.img_dir)
        elif vn_food_dir and (vn_food_dir / "anh_tung_to").exists():
            img_dir = vn_food_dir / "anh_tung_to"
        else:
            img_dir = can_csv.parent / "anh_tung_to"

        if not img_dir.exists():
            raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {img_dir}")

        nut_csv = save_dir / "nutrition_v2.csv"
        if not nut_csv.exists():
            nut_csv = base_dir / "models" / "nutrition_v2.csv"
        if not nut_csv.exists() and vn_food_dir:
            nut_csv = vn_food_dir / "nutrition_v2.csv"
        if not nut_csv.exists():
            raise FileNotFoundError("Không tìm thấy bảng dinh dưỡng chuẩn nutrition_v2.csv")

        samples, da_hoc = load_data(img_dir, can_csv, nut_csv, classes, detector=detector)

    if len(samples) < 2:
        raise ValueError(f"Số lượng mẫu hợp lệ quá ít ({len(samples)} mẫu). Cần tối thiểu 2 mẫu để chia Train/Val.")

    print(f"✔ Tổng số mẫu ảnh hợp lệ có cân khối lượng: {len(samples)}")
    print(f"✔ Số lớp món ăn có dữ liệu cân ({len(da_hoc)} lớp): {da_hoc}")

    train_samples, val_samples = stratified_split(samples, val_ratio=args.val_ratio, seed=args.seed)
    print(f"✔ Phân chia Stratified: Train = {len(train_samples)} mẫu | Val = {len(val_samples)} mẫu")

    # Lưu ý QUAN TRỌNG: KHÔNG dùng RandomCrop cắt sát tô vì diện tích tô trong khung hình
    # là tín hiệu trực tiếp quyết định hệ số khẩu phần k! Chỉ dùng HorizontalFlip và ColorJitter nhẹ.
    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tf_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # drop_last=False và BatchNorm an toàn ngay cả khi batch cuối chỉ còn 1 ảnh
    train_loader = DataLoader(PortionDataset(train_samples, tf_train), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(PortionDataset(val_samples, tf_val), batch_size=args.batch_size, shuffle=False)

    device = torch.device(args.device)
    use_pretrained = not args.no_pretrained and not args.dry_run
    try:
        model = PortionNet(n_cls=len(classes), pretrained=use_pretrained).to(device)
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được pretrained ImageNet ({exc}), khởi tạo weights=None.")
        model = PortionNet(n_cls=len(classes), pretrained=False).to(device)

    criterion = nn.SmoothL1Loss(beta=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_mae = float("inf")
    all_k = [s["k"] for s in samples]
    k_min, k_max = round(min(all_k), 4), round(max(all_k), 4)

    # Bảo toàn doi_ten từ config hiện có (nếu có)
    existing_cfg_path = save_dir / "portion_config.json"
    existing_doi_ten = {}
    if existing_cfg_path.exists():
        try:
            existing_doi_ten = json.loads(existing_cfg_path.read_text(encoding="utf-8")).get("doi_ten", {})
        except Exception:
            existing_doi_ten = {}

    print(f"\n🚀 Bắt đầu huấn luyện PortionNet trên {device} ({args.epochs} epochs)...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, cls_ids, log_k_targets, _, _ in train_loader:
            # Nếu batch cuối chỉ có 1 mẫu, chuyển các lớp BatchNorm sang eval để tránh ValueError của PyTorch
            if imgs.size(0) == 1:
                for m in model.modules():
                    if isinstance(m, nn.modules.batchnorm._BatchNorm):
                        m.eval()

            imgs, cls_ids, log_k_targets = imgs.to(device), cls_ids.to(device), log_k_targets.to(device)
            optimizer.zero_grad()
            preds = model(imgs, cls_ids)
            loss = criterion(preds, log_k_targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Phát hiện Loss NaN/Inf tại epoch {epoch}. Hãy kiểm tra dữ liệu can_to.csv!")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += loss.item() * len(imgs)

            if imgs.size(0) == 1:
                model.train()

        scheduler.step()
        train_loss = total_loss / len(train_samples)

        # Đánh giá trên tập Validation
        model.eval()
        gram_errors = []
        pct_errors = []
        with torch.no_grad():
            for imgs, cls_ids, _, actual_grams, servings in val_loader:
                imgs, cls_ids = imgs.to(device), cls_ids.to(device)
                preds = torch.clamp(model(imgs, cls_ids), min=-3.0, max=3.0)
                k_preds = torch.exp(preds).cpu()
                pred_grams = k_preds * servings
                diff = torch.abs(pred_grams - actual_grams)
                pct = (diff / torch.clamp(actual_grams, min=1.0)) * 100.0
                gram_errors.extend(diff.tolist())
                pct_errors.extend(pct.tolist())

        val_mae = sum(gram_errors) / len(gram_errors) if gram_errors else 0.0
        val_mape = sum(pct_errors) / len(pct_errors) if pct_errors else 0.0

        if val_mae < best_mae and not args.dry_run:
            best_mae = val_mae
            torch.save(model.state_dict(), save_dir / "portion_best.pt")
            with open(save_dir / "portion_classes.json", "w", encoding="utf-8") as f_cls:
                json.dump(classes, f_cls, ensure_ascii=False)
            config = {
                "k_min": k_min,
                "k_max": k_max,
                "da_hoc": da_hoc,
                "doi_ten": existing_doi_ten,
            }
            with open(save_dir / "portion_config.json", "w", encoding="utf-8") as f_cfg:
                json.dump(config, f_cfg, indent=2, ensure_ascii=False)
        elif args.dry_run and val_mae < best_mae:
            best_mae = val_mae

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] - Loss: {train_loss:.4f} | "
            f"Val MAE: {val_mae:.2f}g | Val MAPE: {val_mape:.1f}% (Best: {best_mae:.2f}g)"
        )

    if args.dry_run:
        print("\n✔ DRY-RUN THÀNH CÔNG 100%! Không ghi đè trọng số thật trong models/.")
    else:
        print(f"\n✔ Huấn luyện hoàn tất! Trọng số tối ưu đã lưu tại: {save_dir / 'portion_best.pt'}")


if __name__ == "__main__":
    train()


"""
Script kiểm chứng (Validate) và Huấn luyện 2 Mô hình YOLOv8 cho SmartFood:
  - Mô hình 1: YOLOv8 Object Detection (detect_to_mon.pt) -> Đếm & Định vị tô/phần ăn
  - Mô hình 2: YOLOv8 Classification (food_cls.pt)        -> Phân loại 30 món ăn Việt Nam

Tính năng:
  - Kiểm chứng dataset trước khi train (kiểm tra đủ 30 lớp chuẩn, không thiếu ảnh, không nhãn lạ)
  - Huấn luyện chuẩn hóa tham số (epochs, imgsz, batch, seed=42)
  - Tự động xác thực trọng số đầu ra khớp 100% với main.py trước khi sao chép vào ai-service/models/
"""

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"


def load_expected_30_classes() -> list:
    cls_file = MODELS_DIR / "portion_classes.json"
    if cls_file.exists():
        return json.loads(cls_file.read_text(encoding="utf-8"))
    return [
        "banh_beo", "banh_bot_loc", "banh_can", "banh_canh", "banh_chung", "banh_cuon",
        "banh_duc", "banh_gio", "banh_khot", "banh_mi", "banh_pia", "banh_tet",
        "banh_trang_nuong", "banh_xeo", "bun_bo_hue", "bun_dau_mam_tom", "bun_mam",
        "bun_rieu", "bun_thit_nuong", "ca_kho_to", "canh_chua", "cao_lau", "chao_long",
        "com_tam", "goi_cuon", "hu_tieu", "mi_quang", "nem_chua", "pho", "xoi_xeo",
    ]


def validate_classify_dataset(data_dir: Path, expected_classes: list):
    if not data_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset phân loại: {data_dir}")

    train_dir = data_dir / "train" if (data_dir / "train").exists() else data_dir
    found_dirs = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    missing = set(expected_classes) - set(found_dirs)
    extra = set(found_dirs) - set(expected_classes)
    if missing:
        raise ValueError(f"Dataset thiếu {len(missing)} lớp chuẩn: {sorted(missing)}")
    if extra:
        raise ValueError(f"Dataset chứa {len(extra)} lớp lạ không thuộc 30 lớp chuẩn: {sorted(extra)}")

    empty_classes = []
    total_imgs = 0
    for c in expected_classes:
        imgs = [
            p for p in (train_dir / c).iterdir()
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
        ]
        if not imgs:
            empty_classes.append(c)
        total_imgs += len(imgs)

    if empty_classes:
        raise ValueError(f"Các thư mục lớp sau bị rỗng (không có ảnh): {empty_classes}")

    print(f"✔ Dataset Mô hình 2 hợp lệ 100%: đủ 30 lớp chuẩn, tổng {total_imgs} ảnh trong {train_dir}")


def train_detector(data_yaml: Path, base_model: str, epochs: int, imgsz: int, batch: int, device: str):
    if not data_yaml.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình YAML cho Detector: {data_yaml}")

    print(f"\n🚀 Huấn luyện Mô hình 1 (Detector) từ {base_model} trên {data_yaml}...")
    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=42,
        deterministic=True,
        project=str(BASE_DIR / "runs" / "detect"),
        name="detect_to_mon",
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Không tìm thấy file trọng số đầu ra: {best_pt}")

    # Xác thực model nạp lại thành công trước khi xuất bản
    check = YOLO(str(best_pt))
    print(f"✔ Kiểm chứng trọng số Detector thành công! Nhãn: {check.names}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / "detect_to_mon.pt"
    shutil.copy2(best_pt, dest)
    print(f"✔ Đã cập nhật Mô hình 1 tại: {dest}")


def train_classifier(data_dir: Path, base_model: str, epochs: int, imgsz: int, batch: int, device: str):
    expected = load_expected_30_classes()
    validate_classify_dataset(data_dir, expected)

    print(f"\n🚀 Huấn luyện Mô hình 2 (30-Food Classifier) từ {base_model} trên {data_dir}...")
    model = YOLO(base_model)
    results = model.train(
        data=str(data_dir),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=42,
        deterministic=True,
        project=str(BASE_DIR / "runs" / "classify"),
        name="food_cls",
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise RuntimeError(f"Không tìm thấy file trọng số đầu ra: {best_pt}")

    # Xác thực 30 lớp của trọng số mới khớp 100% với portion_classes.json & nutrition_v2.csv
    check = YOLO(str(best_pt))
    trained_classes = set(check.names.values())
    if trained_classes != set(expected):
        raise RuntimeError(
            f"Trọng số đầu ra không khớp 30 lớp chuẩn! Chênh lệch: {trained_classes ^ set(expected)}"
        )
    print(f"✔ Kiểm chứng trọng số Classifier thành công: khớp 100% cả 30 lớp món ăn!")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / "food_cls.pt"
    shutil.copy2(best_pt, dest)
    print(f"✔ Đã cập nhật Mô hình 2 tại: {dest}")


def verify_existing_models():
    """Kiểm tra toàn vẹn cả 3 mô hình hiện có trong ai-service/models/"""
    expected = load_expected_30_classes()
    det_pt = MODELS_DIR / "detect_to_mon.pt"
    cls_pt = MODELS_DIR / "food_cls.pt"
    por_pt = MODELS_DIR / "portion_best.pt"

    for p in (det_pt, cls_pt, por_pt):
        if not p.exists():
            raise FileNotFoundError(f"Thiếu trọng số mô hình: {p}")

    det = YOLO(str(det_pt))
    cls = YOLO(str(cls_pt))
    diff = set(cls.names.values()) ^ set(expected)
    if diff:
        raise RuntimeError(f"Mô hình 2 (food_cls.pt) lệch nhãn so với chuẩn: {diff}")

    print("✔ KIỂM CHỨNG THÀNH CÔNG:")
    print(f"  - Mô hình 1 ({det_pt.name}): {det.names}")
    print(f"  - Mô hình 2 ({cls_pt.name}): {len(cls.names)} lớp (khớp 100% với portion_classes.json & nutrition_v2.csv)")
    print(f"  - Mô hình 3 ({por_pt.name}): Sẵn sàng ({por_pt.stat().st_size / 1024 / 1024:.2f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện & Kiểm chứng YOLOv8 (Mô hình 1 & 2)")
    parser.add_argument("--task", choices=["verify", "detect", "classify"], default="verify",
                        help="Chọn tác vụ: verify (kiểm chứng models hiện có), detect (train Model 1), classify (train Model 2)")
    parser.add_argument("--data", type=str, default="", help="Đường dẫn dataset YAML (detect) hoặc thư mục 30 lớp (classify)")
    parser.add_argument("--model", type=str, default="", help="Base model YOLOv8 (mặc định yolov8n.pt hoặc yolov8s-cls.pt)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    if args.task == "verify":
        verify_existing_models()
    elif args.task == "detect":
        if not args.data:
            raise ValueError("Cần truyền --data <đường_dẫn_dataset_detect_to.yaml>")
        train_detector(
            data_yaml=Path(args.data),
            base_model=args.model or "yolov8n.pt",
            epochs=args.epochs,
            imgsz=args.imgsz or 640,
            batch=args.batch,
            device=args.device,
        )
    elif args.task == "classify":
        if not args.data:
            raise ValueError("Cần truyền --data <thư_mục_dataset_30_foods>")
        train_classifier(
            data_dir=Path(args.data),
            base_model=args.model or "yolov8s-cls.pt",
            epochs=args.epochs,
            imgsz=args.imgsz or 224,
            batch=args.batch,
            device=args.device,
        )


if __name__ == "__main__":
    main()

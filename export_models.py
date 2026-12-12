import platform
import sys
from pathlib import Path

from ultralytics import YOLO

VEHICLE_IMGSZ = 448
PARTS_IMGSZ = 352


def main() -> None:
    # Default: OpenVINO untuk CPU Intel/AMD (x86_64), ONNX untuk Apple Silicon (arm64)
    if len(sys.argv) > 1 and sys.argv[1].lower() in ("openvino", "onnx"):
        fmt = sys.argv[1].lower()
    else:
        arch = platform.machine().lower()
        fmt = "onnx" if ("arm" in arch or "aarch64" in arch) else "openvino"

    print(f"[INFO] Mengekspor model ke format: {fmt.upper()}")

    models = [
        (Path("yolo11n-seg.pt"), VEHICLE_IMGSZ),
        (Path("carparts_best.pt"), PARTS_IMGSZ),
    ]

    for model_path, imgsz in models:
        if not model_path.exists():
            print(f"[SKIP] {model_path} tidak ditemukan.")
            continue
        print(f"[INFO] Exporting {model_path} (imgsz={imgsz}) -> {fmt}...")
        model = YOLO(str(model_path))
        exported = model.export(format=fmt, imgsz=imgsz, half=False)


if __name__ == "__main__":
    main()
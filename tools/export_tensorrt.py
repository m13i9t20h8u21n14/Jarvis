"""
Convert Jarvis' YOLO models to TensorRT engines for fast GPU inference on the Jetson.

Run ON THE JETSON, inside the Ultralytics container (engines only work on the GPU that built them):
  python3 tools/export_tensorrt.py            # both models, image size from config.json "jetson"
  python3 tools/export_tensorrt.py --imgsz 320

This takes several minutes per model. Afterwards Jarvis picks up the '.engine' files automatically
(laptop runs are unaffected: they keep using the .pt files). Re-run it if you change yolo_imgsz.
"""

import argparse
import os
from pathlib import Path
import shutil
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODELS = [
    "yolov8n.pt",
    os.path.join("runs", "detect", "train-6", "weights", "best.pt"),
]


def engine_path_for(weights):
    return os.path.splitext(weights)[0] + ".engine"


def export_one(weights, imgsz, half=True, workspace=1):
    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(weights)
    out = model.export(format="engine", imgsz=imgsz, half=half, device=0, workspace=workspace, verbose=False)
    out = str(out)
    target = engine_path_for(weights)
    if os.path.abspath(out) != os.path.abspath(target) and os.path.exists(out):
        shutil.move(out, target)
    print(f"[TensorRT] {weights} -> {target} ({time.time() - t0:.0f} s)")
    return target


def main(argv=None):
    from config_manager import load_config, resolve_device_settings

    parser = argparse.ArgumentParser(description="Export Jarvis YOLO models to TensorRT engines (Jetson).")
    parser.add_argument("--imgsz", type=int, default=None, help="Image size (default: config.json jetson.yolo_imgsz)")
    parser.add_argument("--fp32", action="store_true", help="Build FP32 engines instead of FP16")
    parser.add_argument("--workspace", type=float, default=1, help="TensorRT workspace in GB (keep small on 4 GB boards)")
    args = parser.parse_args(argv)

    try:
        import torch

        if not torch.cuda.is_available():
            print("[TensorRT] CUDA is not available - run this on the Jetson inside the Ultralytics container.")
            return 2
    except ImportError:
        print("[TensorRT] PyTorch is not installed - run this inside the Ultralytics container.")
        return 2

    imgsz = args.imgsz or int(resolve_device_settings(load_config(), force_jetson=True)["yolo_imgsz"])
    os.chdir(PROJECT_ROOT)
    failures = 0
    for weights in MODELS:
        if not os.path.exists(weights):
            print(f"[TensorRT] Skipping {weights} (file not found - copy it from the laptop)")
            continue
        try:
            export_one(weights, imgsz, half=not args.fp32, workspace=args.workspace)
        except Exception as exc:
            failures += 1
            print(f"[TensorRT] Failed for {weights}: {exc}")
    if failures:
        print("[TensorRT] Some exports failed. Jarvis will use the .pt files for those (slower, but it works).")
        return 1
    print(f"[TensorRT] Done. Jarvis will use these engines at {imgsz}px when started on the Jetson.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

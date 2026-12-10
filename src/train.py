"""Fine-tune a YOLO road crack detection model (tuned for 6 GB VRAM GPUs)."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "configs" / "rdd2022.yaml"
DEFAULT_OUTPUT_WEIGHTS = PROJECT_ROOT / "weights" / "road_crack_custom.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train / fine-tune a road crack YOLO model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Path to YOLO dataset YAML (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--base-model",
        default="yolo11s.pt",
        help="Base YOLO checkpoint or existing .pt to fine-tune (default: yolo11s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (default: 640)")
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size; 8 fits comfortably in 6 GB VRAM (default: 8)",
    )
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (default: 4)")
    parser.add_argument("--name", default="road_crack_train", help="Run name under runs/detect/")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training {args.base_model} on {args.data} using device={device}")

    model = YOLO(args.base_model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        amp=True,
        workers=args.workers,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        DEFAULT_OUTPUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, DEFAULT_OUTPUT_WEIGHTS)
        print(f"Copied best trained weights to: {DEFAULT_OUTPUT_WEIGHTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

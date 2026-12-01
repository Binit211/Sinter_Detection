"""Evaluate trained YOLO segmentation weights on the validation or test split."""
import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, help="Path to trained best.pt")
    parser.add_argument("--data", default="data.yaml", help="Dataset YAML path")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {Path(args.weights).resolve()}")
    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset config not found: {Path(args.data).resolve()}")

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        task="segment",
    )
    print(metrics)


if __name__ == "__main__":
    main()

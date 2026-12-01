"""Train an Ultralytics YOLO segmentation model on the sinter dataset."""
import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolo11n-seg.pt", help="Model checkpoint or model YAML")
    parser.add_argument("--data", default="data.yaml", help="Dataset YAML path")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None, help="For example: 0, cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="runs/segment")
    parser.add_argument("--name", default="sinter-yolo11")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_path.resolve()}")

    model = YOLO(args.model)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        task="segment",
    )
    print("Training finished.")
    print(f"Results: {results}")


if __name__ == "__main__":
    main()

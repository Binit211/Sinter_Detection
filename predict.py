"""Run YOLO segmentation inference on an image, folder, video, or webcam."""
import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Image/video path, folder, glob, or webcam index (0)")
    parser.add_argument("--weights", default="runs/segment/sinter-yolo11/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="sinter-results")
    parser.add_argument("--save-txt", action="store_true", help="Save polygon predictions as text labels")
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {Path(args.weights).resolve()}")

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    model.predict(
        source=source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        save=True,
        save_txt=args.save_txt,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()

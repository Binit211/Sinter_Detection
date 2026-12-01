# Sinter Detection

Industrial sinter detection and instance segmentation using Ultralytics YOLO11.

This repository contains the training, inference, and evaluation code for detecting large iron sinters on a conveyor belt. The model predicts pixel-level masks for the class **Sinter**.

## Dataset

Configured for the Roboflow YOLOv8 segmentation export (Sinter-Segmentation v12). Place the extracted dataset in this layout:

```text
dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

The dataset itself is intentionally not tracked in Git. Export/download it separately and check its license and attribution terms before redistribution.

## Environment setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Train

```bash
python train.py --model yolo11n-seg.pt --epochs 100 --imgsz 640 --batch 8
```

Training outputs are saved by Ultralytics under `runs/segment/`.

## Run inference

```bash
python predict.py --source path/to/image-or-video --weights runs/segment/train/weights/best.pt
```

For a webcam, use `--source 0`.

## Evaluate

```bash
python evaluate.py --weights runs/segment/train/weights/best.pt --split test
```

## Repository notes

- Class mapping: `0 = Sinter`.
- Model performance metrics should be added only after running evaluation.
- Dataset files, trained weights, videos, and experiment outputs are excluded from version control by default.

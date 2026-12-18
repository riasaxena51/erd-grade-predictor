"""Train the ERD object detector (YOLOv8n) on the generated dataset.

Usage: python scripts/train.py [--epochs 35] [--imgsz 640]
Writes runs/erd/weights/best.pt and copies it to models/erd_yolov8n.pt.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--imgsz", type=int, default=512)
    a = ap.parse_args()
    model = YOLO("yolov8n.pt")            # small COCO-pretrained model, fine-tuned on ERD shapes
    model.train(data=str(ROOT / "data/synthetic/erd.yaml"), epochs=a.epochs, imgsz=a.imgsz, batch=16,
                workers=2, device="cpu", project=str(ROOT / "runs"), name="erd", exist_ok=True,
                fliplr=0.0, mosaic=0.5, hsv_h=0.0, seed=0, plots=True, verbose=False)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(ROOT / "runs/erd/weights/best.pt", ROOT / "models/erd_yolov8n.pt")
    print("saved models/erd_yolov8n.pt")

"""
Train YOLO model 1: Person_with_seatbelt / Person_without_seatbelt

Steps:
1. pip install roboflow
2. Get your API key from https://app.roboflow.com/settings/api
3. Run this script once to download the dataset, then train.
"""

from roboflow import Roboflow
from ultralytics import YOLO

ROBOFLOW_API_KEY = "YOUR_API_KEY"

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("renuka-ed2ia").project("seat-belt-detection-c2nia")
dataset = project.version(1).download("yolov8")

model = YOLO("yolov8n.pt")
model.train(data=f"{dataset.location}/data.yaml", epochs=50, imgsz=640, batch=16)

# Best weights will be at runs/detect/train/weights/best.pt
# Copy that file to models/seatbelt_best.pt

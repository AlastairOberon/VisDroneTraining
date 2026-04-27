import torch
from roboflow import Roboflow
from ultralytics import YOLO
import os

yaml_path = "/mnt/data/techmindz/TechMindz_Files/TM_AI_Env/Test_CSV/datasets/banuprasadb/visdrone-dataset/versions/1/VisDrone_Sliced/visdrone.yaml"

device = 0 if torch.cuda.is_available() else "cpu"
print(f"Training With: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

model = YOLO("/mnt/data/techmindz/TechMindz_Files/TM_AI_Env/AI_Project/cam_train_n.yaml", task="detect")

results = model.train(
    data=yaml_path,
    epochs=350,
    imgsz=640,
    patience=50,
    mosaic=1.0,
    batch=4,
    device=device,
    project="drone_tracking_project",
    name="v17_small_drone_vision",
    exist_ok=True,
    pretrained=False,
    amp=False,
    workers=12,
    dropout=0.1,
    degrees=15.0,
    optimizer="AdamW",
    cos_lr=True,
    label_smoothing=0.05,
    crop_fraction=1.0,
    perspective=0.0001,
    flipud=0.5,
    mixup=0.1,
    multi_scale=False,
    close_mosaic=15,
    lr0=0.001,
    warmup_epochs=7.0,
    resume=True,
    verbose=True,
)

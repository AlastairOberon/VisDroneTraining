from ultralytics import YOLO

model_path = "/mnt/data/techmindz/runs/detect/drone_tracking_project/v17_small_drone_vision/weights/last.pt"

model = YOLO(model_path)
model.train(resume=True)

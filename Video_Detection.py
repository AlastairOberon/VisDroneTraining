import gradio as gr
from ultralytics import YOLO
import os

model_path = "/mnt/data/techmindz/runs/detect/drone_tracking_project/v17_small_drone_vision/weights/best.pt"
model = YOLO(model_path)

def process_video(video_path):
    results = model.predict(
        source=video_path,
        save=True,
        project="/mnt/data/techmindz/runs/detect/gradio_outputs", 
        name="predict",
        exist_ok=True
    )
    save_dir = results[0].save_dir
    input_filename = os.path.basename(video_path)
    filename_without_ext = os.path.splitext(input_filename)[0]
    output_path = os.path.join(save_dir, f"{filename_without_ext}.avi")
    if not os.path.exists(output_path):
        output_path = os.path.join(save_dir, f"{filename_without_ext}.mp4")
    return output_path

demo = gr.Interface(
    fn=process_video,
    inputs=gr.Video(label="Upload Drone Footage"),
    outputs=gr.Video(label="Detected Output"),
    title="Custom 4-Head YOLO Drone Detection",
    description="Upload an aerial video to see the lightweight Nano model detect urban traffic and pedestrians in real-time."
)

demo.launch(
        allowed_paths=[
            "/mnt/data/techmindz/runs/detect/gradio_outputs",
            "/mnt/data/techmindz/runs/"
        ]
)

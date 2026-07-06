import cv2
import numpy as np
import pandas as pd
import gradio as gr

import database
from pipeline import process_image, process_video

database.init_db()


def run_on_image(image):
    if image is None:
        return None, pd.DataFrame()

    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    annotated_bgr, violations = process_image(bgr)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    df = pd.DataFrame([
        {"Plate Number": v["plate_number"] or "UNREADABLE", "Description": v["description"]}
        for v in violations
    ])
    return annotated_rgb, df


def run_on_video(video_path):
    if video_path is None:
        return pd.DataFrame()

    violations = process_video(video_path)
    df = pd.DataFrame([
        {"Plate Number": v["plate_number"] or "UNREADABLE", "Description": v["description"]}
        for v in violations
    ])
    return df


def load_history():
    rows = database.fetch_violations()
    df = pd.DataFrame(rows, columns=[
        "ID", "Plate Number", "Violation Type", "Description", "Image Path", "Timestamp"
    ])
    return df


with gr.Blocks(title="SafeRoad AI - Seat Belt Violation Detection") as demo:
    gr.Markdown("# SafeRoad AI\nSeat belt violation detection and license plate logging")

    with gr.Tab("Detect - Image"):
        with gr.Row():
            image_input = gr.Image(type="numpy", label="Upload Image")
            image_output = gr.Image(type="numpy", label="Result")
        image_btn = gr.Button("Run Detection")
        image_table = gr.Dataframe(label="Violations Found")
        image_btn.click(run_on_image, inputs=image_input, outputs=[image_output, image_table])

    with gr.Tab("Detect - Video"):
        video_input = gr.Video(label="Upload Video")
        video_btn = gr.Button("Run Detection")
        video_table = gr.Dataframe(label="Violations Found")
        video_btn.click(run_on_video, inputs=video_input, outputs=video_table)

    with gr.Tab("Violation History"):
        history_btn = gr.Button("Refresh")
        history_table = gr.Dataframe()
        history_btn.click(load_history, outputs=history_table)
        demo.load(load_history, outputs=history_table)

if __name__ == "__main__":
    demo.launch()

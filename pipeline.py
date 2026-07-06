import os
import time
import cv2
import config
import database
from detection import detect_persons, detect_plates
from matching import find_nearest_plate
from ocr import extract_plate_text

VIOLATION_CLASS = "Person_without_seatbelt"


def draw_annotations(image, persons, violations):
    annotated = image.copy()
    for p in persons:
        x1, y1, x2, y2 = p["box"]
        color = (0, 0, 255) if p["class_name"] == VIOLATION_CLASS else (0, 200, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, p["class_name"], (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    for v in violations:
        if v["plate_box"] is None:
            continue
        x1, y1, x2, y2 = v["plate_box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 128, 0), 2)
        label = v["plate_number"] or "UNREADABLE"
        cv2.putText(annotated, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 2)

    return annotated


def process_image(image_bgr, save_to_db=True):
    """
    image_bgr: numpy array (OpenCV BGR format)
    Returns: (annotated_image, list_of_violation_records)
    """
    persons = detect_persons(image_bgr)
    violating_persons = [p for p in persons if p["class_name"] == VIOLATION_CLASS]

    violations = []
    if violating_persons:
        plates = detect_plates(image_bgr)

        for person in violating_persons:
            nearest_plate = find_nearest_plate(person["box"], plates)
            plate_box = nearest_plate["box"] if nearest_plate else None

            plate_number = ""
            crop_path = None
            if plate_box:
                plate_number, crop = extract_plate_text(image_bgr, plate_box)
                if crop.size > 0:
                    crop_path = os.path.join(
                        config.EXPORT_DIR, f"plate_{int(time.time()*1000)}.jpg"
                    )
                    cv2.imwrite(crop_path, crop)

            record = {
                "plate_number": plate_number,
                "plate_box": plate_box,
                "description": f"Violation detected with confidence {person['conf']:.2f}",
                "image_path": crop_path,
            }
            violations.append(record)

            if save_to_db:
                database.insert_violation(
                    plate_number=plate_number or None,
                    description=record["description"],
                    image_path=crop_path,
                )

    annotated = draw_annotations(image_bgr, persons, violations)
    return annotated, violations


def process_video(video_path, sample_every_n_frames=10, save_to_db=True):
    """Runs the pipeline on sampled frames of a video. Returns list of all violations."""
    cap = cv2.VideoCapture(video_path)
    all_violations = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % sample_every_n_frames == 0:
            _, violations = process_image(frame, save_to_db=save_to_db)
            all_violations.extend(violations)
        frame_idx += 1

    cap.release()
    return all_violations

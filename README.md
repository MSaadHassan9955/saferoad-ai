Author : "Muhammad Saad Hassan"


# SafeRoad AI — Seat Belt Violation Detection & License Plate Logging

Detects drivers without seat belts, finds the nearest license plate, reads the
plate number with OCR, and logs the violation to PostgreSQL. UI built with Gradio.

## Pipeline

```
Image/Video → YOLO (seatbelt model) → detect all persons
           → filter Person_without_seatbelt
           → YOLO (plate model) → detect all plates
           → match nearest plate to each violator
           → crop plate → OCR (Tesseract) → plate number
           → save to PostgreSQL
           → show in Gradio UI
```

## Project Structure

```
saferoad/
├── config.py         # paths, thresholds, DB settings
├── database.py       # PostgreSQL schema + insert/fetch
├── detection.py       # loads both YOLO models, runs inference
├── matching.py        # nearest-plate-to-person logic
├── ocr.py              # plate cropping + Tesseract OCR
├── pipeline.py         # full workflow, image + video
├── app.py               # Gradio UI
├── train_seatbelt.py    # trains YOLO model 1
├── train_plate.py       # trains YOLO model 2
├── requirements.txt
└── models/               # put seatbelt_best.pt and plate_best.pt here
```

## Setup

1. Install system dependencies:
   ```
   sudo apt install tesseract-ocr postgresql
   ```

2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Create the database:
   ```
   createdb saferoad
   ```
   Or set `DB_HOST`, `DB_USER`, `DB_PASSWORD`, `DB_NAME` as environment variables.

## Train the Models

Both datasets are on Roboflow. Add your API key inside each script, then run:

```
python train_seatbelt.py
python train_plate.py
```

Copy the resulting `best.pt` files into `models/`:
- `models/seatbelt_best.pt`
- `models/plate_best.pt`

If your dataset's class order differs, update `SEATBELT_CLASSES` in `config.py`
to match your `data.yaml`.

## Run

```
python app.py
```

Opens a Gradio UI with three tabs: image detection, video detection, and
violation history (pulled from the database).

## Database Schema

| Field           | Description                          |
|-----------------|---------------------------------------|
| plate_number    | OCR-extracted plate text              |
| violation_type  | "No Seatbelt"                         |
| description     | detection confidence / notes          |
| image_path      | path to the saved cropped plate image |
| created_at      | timestamp                             |

## Deploy on Hugging Face Spaces

1. Create a new Space, SDK = Gradio.
2. Upload all files in this folder, plus your trained `models/*.pt` files.
3. Since Spaces don't include PostgreSQL, either:
   - point `DB_HOST` etc. (as Space secrets) to an external managed Postgres
     (e.g. Supabase, Neon, Railway), or
   - swap `database.py` for SQLite if you just want a self-contained demo.
4. Set `app.py` as the Space entry point.

## Notes

- The original project brief listed `violation_type: No Helmet`; since this
  project detects seat belts, `config.VIOLATION_TYPE` is set to "No Seatbelt".
  Change it in `config.py` if needed.
- `find_nearest_plate` uses simple center-to-center distance. If a scene has
  multiple vehicles close together, consider constraining the match to plates
  below the person's bounding box (typical camera angle) for higher accuracy.

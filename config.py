import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# YOLO model weights (train these separately, see train_seatbelt.py / train_plate.py)
SEATBELT_MODEL_PATH = os.path.join(BASE_DIR, "models", "seatbelt_best.pt")
PLATE_MODEL_PATH = os.path.join(BASE_DIR, "models", "plate_best.pt")

# Class names must match your trained YOLO model's data.yaml order
SEATBELT_CLASSES = {
    0: "Person_with_seatbelt",
    1: "Person_without_seatbelt",
}

# Detection thresholds
PERSON_CONF_THRESHOLD = 0.4
PLATE_CONF_THRESHOLD = 0.3

# OCR
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")  # set if tesseract is not on PATH

# Database (PostgreSQL)
DB_CONFIG = {
    "host": os.environ.get("DB_HOST", "localhost"),
    "port": os.environ.get("DB_PORT", "5432"),
    "dbname": os.environ.get("DB_NAME", "saferoad"),
    "user": os.environ.get("DB_USER", "postgres"),
    "password": os.environ.get("DB_PASSWORD", "postgres"),
}

VIOLATION_TYPE = "No Seatbelt"

# Where cropped violation images are saved
EXPORT_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)

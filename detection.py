from ultralytics import YOLO
import config

_seatbelt_model = None
_plate_model = None


def load_models():
    global _seatbelt_model, _plate_model
    if _seatbelt_model is None:
        _seatbelt_model = YOLO(config.SEATBELT_MODEL_PATH)
    if _plate_model is None:
        _plate_model = YOLO(config.PLATE_MODEL_PATH)
    return _seatbelt_model, _plate_model


def detect_persons(image):
    """Returns list of dicts: {box: (x1,y1,x2,y2), class_name, conf}"""
    model, _ = load_models()
    results = model.predict(image, conf=config.PERSON_CONF_THRESHOLD, verbose=False)[0]

    persons = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        class_name = config.SEATBELT_CLASSES.get(cls_id, str(cls_id))
        persons.append({"box": (x1, y1, x2, y2), "class_name": class_name, "conf": conf})
    return persons


def detect_plates(image):
    """Returns list of dicts: {box: (x1,y1,x2,y2), conf}"""
    _, model = load_models()
    results = model.predict(image, conf=config.PLATE_CONF_THRESHOLD, verbose=False)[0]

    plates = []
    for box in results.boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        plates.append({"box": (x1, y1, x2, y2), "conf": conf})
    return plates

import math


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def find_nearest_plate(person_box, plates):
    """plates: list of {box, conf}. Returns the closest plate dict or None."""
    if not plates:
        return None

    person_center = box_center(person_box)
    nearest = min(plates, key=lambda p: distance(person_center, box_center(p["box"])))
    return nearest

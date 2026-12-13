"""YOLOv11 auto-cropper: finds the main product in a cluttered photo and crops it.
Falls back to the full image when nothing is detected."""
from __future__ import annotations

from PIL import Image
from ultralytics import YOLO

from config.settings import settings

YOLO_WEIGHTS = getattr(settings, "YOLO_MODEL_NAME", "yolo11m.pt")

# COCO classes that are retail products (no shoes/watches/apparel in COCO!)
RETAIL_CLASSES = {
    "backpack", "handbag", "suitcase", "chair", "couch", "bed",
    "dining table", "clock", "vase", "bottle", "cup", "laptop", "cell phone",
}

_det = None


def _get_detector():
    global _det
    if _det is None:
        _det = YOLO(YOLO_WEIGHTS)
    return _det


def crop_main_object(img: Image.Image, conf: float = settings.YOLO_CONF_THRESHOLD, margin: float = 0.05,
                     only_retail: bool = True) -> tuple[Image.Image, dict]:
    """Return (cropped_image, info). info['detected'] is False when we fell back to the full image."""
    img = img.convert("RGB")
    det = _get_detector()
    r = det(img, conf=conf, verbose=False)[0]

    best, best_conf = None, 0.0
    for box in r.boxes:
        name = det.names[int(box.cls)]
        if only_retail and name not in RETAIL_CLASSES:
            continue
        c = float(box.conf)
        if c > best_conf:
            best, best_conf, best_name = box, c, name

    if best is None:
        return img, {"detected": False}

    x1, y1, x2, y2 = best.xyxy[0].tolist()
    w, h = img.size
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    box_px = (max(0, int(x1 - mx)), max(0, int(y1 - my)),
              min(w, int(x2 + mx)), min(h, int(y2 + my)))
    return img.crop(box_px), {"detected": True, "label": best_name,
                              "conf": best_conf, "box": box_px}


# ---------- Segmentation version: removes the background (paints it white) ----------
from PIL import ImageDraw

_seg = None


def _get_seg():
    global _seg
    if _seg is None:
        _seg = YOLO(YOLO_WEIGHTS.replace(".pt", "-seg.pt"))
    return _seg


def crop_main_object_white_bg(img: Image.Image, conf: float = settings.YOLO_CONF_THRESHOLD, margin: float = 0.05,
                              only_retail: bool = True) -> tuple[Image.Image, dict]:
    """Like crop_main_object, but the pixels outside the object's mask become white."""
    img = img.convert("RGB")
    seg = _get_seg()
    r = seg(img, conf=conf, verbose=False)[0]

    best_i, best_conf = None, 0.0
    if r.masks is not None:
        for i, box in enumerate(r.boxes):
            name = seg.names[int(box.cls)]
            if only_retail and name not in RETAIL_CLASSES:
                continue
            c = float(box.conf)
            if c > best_conf:
                best_i, best_conf, best_name = i, c, name

    if best_i is None:
        return img, {"detected": False}

    poly = [tuple(p) for p in r.masks.xy[best_i]]
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).polygon(poly, fill=255)
    clean = Image.composite(img, Image.new("RGB", img.size, (255, 255, 255)), mask)

    x1, y1, x2, y2 = r.boxes.xyxy[best_i].tolist()
    w, h = img.size
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    box_px = (max(0, int(x1 - mx)), max(0, int(y1 - my)),
              min(w, int(x2 + mx)), min(h, int(y2 + my)))
    return clean.crop(box_px), {"detected": True, "label": best_name,
                                "conf": best_conf, "box": box_px}

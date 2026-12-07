"""Decode of a raw YOLO output [1, 4 + classes, N] (YOLOv8-style, boxes as cx, cy, w, h in input pixels).

The model itself is not part of this repo (see NOTICE.md). Any 10-class BDD100K detector with the
class order person, rider, car, truck, bus, train, motor, bike, traffic light, traffic sign
and a raw head works. Same steps as the app: best class per anchor, one confidence threshold,
class-aware NMS (IoU 0.7) before mapping back to the frame.
"""
from __future__ import annotations

import numpy as np

CLASS_NAMES = ["person", "rider", "car", "truck", "bus", "train", "motorbike", "bicycle",
               "traffic light", "traffic sign"]
ROAD_USERS = (0, 1, 2, 3, 4, 6, 7)   # train, lights and signs are dropped


def letterbox_params(frame_w: int, frame_h: int, in_w: int = 960, in_h: int = 544):
    """Scale and padding that fit the frame in the model input keeping the aspect ratio."""
    s = min(in_w / frame_w, in_h / frame_h)
    new_w, new_h = round(frame_w * s), round(frame_h * s)
    return s, (in_w - new_w) // 2, (in_h - new_h) // 2, new_w, new_h


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets, iou_thr: float = 0.7):
    """Class-aware NMS on dicts with box, cls, conf."""
    out = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(o["cls"] != d["cls"] or iou(o["box"], d["box"]) < iou_thr for o in out):
            out.append(d)
    return out


def decode(output: np.ndarray, frame_w: int, frame_h: int, in_w: int = 960, in_h: int = 544,
           conf_thr: float = 0.25, classes=ROAD_USERS):
    """output (1, 4+C, N) -> list of {'box': (x1,y1,x2,y2) in frame px, 'cls', 'conf'}."""
    out = np.asarray(output)
    if out.ndim != 3 or out.shape[0] != 1 or out.shape[1] <= 4:
        raise ValueError(f"expected raw YOLO output [1, 4+classes, N], got {out.shape}")
    pred = out[0]
    scores = pred[4:]
    cls = scores.argmax(axis=0)
    conf = scores.max(axis=0)
    keep = (conf >= conf_thr) & np.isin(cls, classes)
    s, pad_x, pad_y, _, _ = letterbox_params(frame_w, frame_h, in_w, in_h)
    cand = []
    for i in np.flatnonzero(keep):
        cx, cy, w, h = (float(v) for v in pred[:4, i])
        if not (w > 0 and h > 0):
            continue
        box = ((cx - w / 2 - pad_x) / s, (cy - h / 2 - pad_y) / s,
               (cx + w / 2 - pad_x) / s, (cy + h / 2 - pad_y) / s)
        box = (max(0.0, box[0]), max(0.0, box[1]), min(float(frame_w), box[2]), min(float(frame_h), box[3]))
        if box[2] > box[0] and box[3] > box[1]:
            cand.append({"box": box, "cls": int(cls[i]), "conf": float(conf[i])})
    return nms(cand)

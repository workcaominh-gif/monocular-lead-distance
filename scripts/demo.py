#!/usr/bin/env python3
"""Render boxes + distance overlay on a dashcam video with a Core ML BDD100K YOLO detector.

Needs (macOS): numpy, opencv-python, pillow, coremltools, and a detector you export yourself
(see README, the weights are AGPL-3.0 and are not in this repo).

    python scripts/demo.py --video video.mp4 --model BDD100K_YOLO26n.mlpackage --out media/demo.mp4 \
        [--segment-dir <comma2k19 segment folder>] [--focal 910] [--camera-height 1.3]

Camera model: pinhole with the given focal length (px) and camera height (m) over a flat road. The horizon is
fitted from the detections themselves over the last 8 s (leaddist.fit_horizon); until it is found the horizon is
the image middle and the overlay says so. If --segment-dir (comma2k19) is given, the CAN speed is read and the
Circular 38/2024 gap is checked for the lead car. Distances are estimates: nothing here is ground truth.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from leaddist import (CameraModel, TYPICAL_HEIGHT, blended_distance, fit_horizon, gap_status,  # noqa: E402
                      ground_distance, safe_gap_m, size_distance, wheels_hidden)
from leaddist.detector import CLASS_NAMES, decode, letterbox_params  # noqa: E402
from leaddist.lead import pick_lead  # noqa: E402

COLORS = {0: (60, 200, 255), 1: (60, 200, 255), 2: (80, 220, 80), 3: (255, 180, 60), 4: (255, 180, 60),
          6: (255, 120, 200), 7: (255, 120, 200)}
IN_W, IN_H = 960, 544
MAX_RANGE = 80.0   # objects estimated farther than this are not drawn or used as lead
NAMES = {0: "person", 1: "rider", 2: "car", 3: "truck", 4: "bus", 6: "motorbike", 7: "bicycle"}


class CoreMLDetector:
    def __init__(self, path):
        import coremltools as ct
        from PIL import Image
        self.Image = Image
        self.model = ct.models.MLModel(str(path))
        spec = self.model.get_spec()
        self.input = spec.description.input[0].name
        self.output = spec.description.output[0].name

    def __call__(self, frame_bgr, conf_thr):
        h, w = frame_bgr.shape[:2]
        s, px, py, nw, nh = letterbox_params(w, h, IN_W, IN_H)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((IN_H, IN_W, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = resized
        img = self.Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        out = self.model.predict({self.input: img})[self.output]
        return decode(out, w, h, IN_W, IN_H, conf_thr=conf_thr)


def load_speed(segment_dir):
    """(times, speeds m/s) relative to the first video frame, from comma2k19 processed_log, or None."""
    d = Path(segment_dir)
    try:
        t = np.load(d / "processed_log__CAN__speed__t", allow_pickle=False).ravel()
        v = np.load(d / "processed_log__CAN__speed__value", allow_pickle=False).ravel()
        ft = np.load(d / "global_pose__frame_times", allow_pickle=False).ravel()
    except (OSError, ValueError):
        return None
    return t - ft[0], v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True, help="Core ML .mlpackage of a 10-class BDD100K YOLO (raw head)")
    ap.add_argument("--out", required=True, help="output mp4")
    ap.add_argument("--log", help="optional jsonl with one line per processed frame")
    ap.add_argument("--segment-dir", help="comma2k19 segment folder (for CAN speed)")
    ap.add_argument("--focal", type=float, default=910.0, help="focal length in pixels of the full frame")
    ap.add_argument("--camera-height", type=float, default=1.3, help="camera height above the road, metres (assumed)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--start", type=float, default=0.0, help="start second")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = to the end")
    ap.add_argument("--stride", type=int, default=2, help="detect on every n-th frame")
    ap.add_argument("--out-width", type=int, default=720)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(args.start * fps)
    last = first + int(args.seconds * fps) if args.seconds > 0 else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    speed = load_speed(args.segment_dir) if args.segment_dir else None
    det = CoreMLDetector(args.model)
    ow = args.out_width
    oh = int(round(H * ow / W / 2) * 2)
    out_fps = fps / args.stride
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (ow, oh))
    log = open(args.log, "w") if args.log else None
    window = deque()           # (time, bottom, scale) road-user samples for the horizon fit, last 8 s
    horizon, horizon_src = 0.5, "default 0.5 (no fit yet)"
    n = first
    frames = 0
    while n < last:
        ok, frame = cap.read()
        if not ok:
            break
        if (n - first) % args.stride:
            n += 1
            continue
        t = n / fps
        dets = det(frame, args.conf)
        boxes = [d["box"] for d in dets]
        for d in dets:
            b = d["box"]
            if d["cls"] in (2, 6) and d["conf"] >= 0.5 and b[1] > 0.01 * H and b[3] < 0.97 * H \
                    and b[0] > 0.015 * W and b[2] < 0.985 * W and b[3] - b[1] > 12 and not wheels_hidden(b, boxes):
                window.append((t, b[3], (b[3] - b[1]) / (1.5 if d["cls"] == 2 else 1.0)))
        while window and (t - window[0][0] > 8):
            window.popleft()
        fit = fit_horizon([(s, bt) for _, bt, s in window], args.camera_height, H)
        if fit:
            horizon, horizon_src = fit[0], "fitted from road users"
        cam = CameraModel(W, H, args.focal, horizon, args.camera_height)
        objs = []
        for d in dets:
            if d["cls"] not in TYPICAL_HEIGHT:
                continue
            b = d["box"]
            size = size_distance(cam, b, TYPICAL_HEIGHT[d["cls"]])
            if size is None:
                continue
            g = None
            if d["cls"] != 1 and d["cls"] != 5 and not wheels_hidden(b, boxes) and fit:
                g = ground_distance(cam, b)       # the app uses the ground plane only while the horizon is sure
            dist, w = blended_distance(g, size)
            rough = d["cls"] in (0, 1, 6, 7) or w == 0.0
            if dist > MAX_RANGE:
                continue
            objs.append({**d, "dist": dist, "ground": g, "size": size, "w": w, "rough": rough, "focal": args.focal})
        lead = pick_lead(objs, W)
        v_kmh = None
        if speed is not None:
            v_kmh = float(np.interp(t, speed[0], speed[1])) * 3.6
        # draw
        vis = frame.copy()
        for o in sorted(objs, key=lambda o: -o["dist"]):
            x1, y1, x2, y2 = (int(v) for v in o["box"])
            col = COLORS.get(o["cls"], (200, 200, 200))
            thick = 5 if o is lead else 2
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
            label = f"{'~' if o['rough'] else ''}{o['dist']:.0f} m"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            cv2.rectangle(vis, (x1, max(0, y1 - th - 12)), (x1 + tw + 10, y1), col, -1)
            cv2.putText(vis, label, (x1 + 5, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(vis, (0, int(horizon * H)), (W, int(horizon * H)), (200, 200, 60), 1)
        lines = [f"horizon {horizon:.3f} ({horizon_src}); f={args.focal:.0f}px h={args.camera_height:.2f}m (assumed)"]
        if lead:
            g_text = "-" if lead["ground"] is None else format(lead["ground"], ".1f")
            lines.append(f"lead: {NAMES[lead['cls']]} {lead['dist']:.1f} m (ground {g_text}, size {lead['size']:.1f})")
        else:
            lines.append("lead: none in path")
        if v_kmh is not None:
            need = safe_gap_m(v_kmh)
            need_text = "none under 60 km/h" if need is None else format(need, ".0f") + " m"
            status = gap_status(lead["dist"] if lead else None, v_kmh)
            lines.append(f"speed {v_kmh:.0f} km/h; Circular 38/2024 gap: {need_text}; status {status}")
        for i, text in enumerate(lines):
            y = 38 + 42 * i
            cv2.putText(vis, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(cv2.resize(vis, (ow, oh), interpolation=cv2.INTER_AREA))
        if log:
            log.write(json.dumps({"t": round(t, 3), "horizon": round(horizon, 4), "fit": bool(fit), "speed_kmh": v_kmh,
                                  "objs": [{"cls": NAMES[o["cls"]], "box": [round(v, 1) for v in o["box"]],
                                            "conf": round(o["conf"], 3), "dist": round(o["dist"], 2),
                                            "ground": None if o["ground"] is None else round(o["ground"], 2),
                                            "size": round(o["size"], 2), "lead": o is lead} for o in objs]}) + "\n")
        frames += 1
        n += 1
    writer.release()
    if log:
        log.close()
    print(f"wrote {args.out}: {frames} frames at {out_fps:g} fps")


if __name__ == "__main__":
    main()

"""A small in-path rule that picks the lead box for the demo.

This is NOT the app's lead selection (AheadSelector / lane-aware policy, not extracted). It is a plain
rule so the demo has a lead: the nearest car, truck or bus whose box centre is within a corridor around
the image centre line, with the corridor narrowing with distance. Without lane lines this can pick a
car in the next lane in a curve; the demo says so.
"""
from __future__ import annotations

from typing import Optional, Sequence

FOLLOW_CLASSES = (2, 3, 4)   # car, truck, bus


def pick_lead(objs: Sequence[dict], frame_w: float, half_width_m: float = 1.8) -> Optional[dict]:
    """objs: dicts with 'box', 'cls', 'dist' (m) and the camera 'focal' in px under key 'focal'.

    The centre of the box must be within half_width_m metres of the camera's forward line at its distance
    (x = (cx - W/2) / focal x distance).
    """
    best = None
    for o in objs:
        if o["cls"] not in FOLLOW_CLASSES or o.get("dist") is None:
            continue
        cx = (o["box"][0] + o["box"][2]) / 2.0
        lateral = (cx - frame_w / 2.0) / o["focal"] * o["dist"]
        if abs(lateral) <= half_width_m and (best is None or o["dist"] < best["dist"]):
            best = o
    return best

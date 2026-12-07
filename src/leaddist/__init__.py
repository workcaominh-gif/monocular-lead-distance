"""Distance to the lead vehicle (and other road users) from one camera.

geometry   ground-plane distance from the box bottom, size prior, horizon <-> pitch, horizon fit
following  Vietnam Circular 38/2024/TT-BGTVT minimum following distance by speed
detector   decode of a raw YOLO [1, 4+classes, N] output, class-aware NMS, letterbox
lead       a small in-path rule that picks the lead box for the demo
"""
from .geometry import (  # noqa: F401
    CameraModel, TYPICAL_HEIGHT, blended_distance, fit_horizon, ground_distance,
    horizon_from_pitch, pitch_from_horizon, size_distance, wheels_hidden,
)
from .following import SAFE_GAP_TABLE, safe_gap_m, gap_status  # noqa: F401

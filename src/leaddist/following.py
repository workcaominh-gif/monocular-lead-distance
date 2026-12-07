"""Minimum following distance in Vietnam, Circular 38/2024/TT-BGTVT, Article 11.

In force from 1 January 2025, for a dry, straight, clear road. The table as used by the app
(source comment in WarningRules.swift and the Warning screen reference in the app README):

    speed 60 km/h              -> 35 m
    over 60, up to 80 km/h     -> 55 m
    over 80, up to 100 km/h    -> 70 m
    over 100, up to 120 km/h   -> 100 m

Below 60 km/h the rule sets no number (keep a gap suited to the traffic), so no gap is required.
Rain, fog or curves need more. This is a reminder, not legal advice: check the text of the Circular.
(The app transcribed these four rows from the Circular; this repo did not re-read the official text.)
"""
from __future__ import annotations

from typing import Optional

# (speed upper bound km/h inclusive, metres)
SAFE_GAP_TABLE = ((60.0, 35.0), (80.0, 55.0), (100.0, 70.0), (120.0, 100.0))
MINIMUM_SPEED_KMH = 60.0


def safe_gap_m(speed_kmh: float) -> Optional[float]:
    """Required gap in metres at this speed, or None below 60 km/h (the rule sets no number).

    Above 120 km/h the table has no row; the last row (100 m) is returned, as the app does.
    """
    if speed_kmh != speed_kmh or speed_kmh in (float("inf"), float("-inf")) or speed_kmh < MINIMUM_SPEED_KMH:
        return None
    for upper, metres in SAFE_GAP_TABLE:
        if speed_kmh <= upper:
            return metres
    return SAFE_GAP_TABLE[-1][1]


def gap_status(distance_m: Optional[float], speed_kmh: Optional[float]) -> str:
    """'ok', 'too close' or 'n/a' (no distance, no speed, or speed under 60 km/h)."""
    if distance_m is None or speed_kmh is None:
        return "n/a"
    need = safe_gap_m(speed_kmh)
    if need is None:
        return "n/a"
    return "too close" if distance_m < need else "ok"

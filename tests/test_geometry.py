"""Synthetic tests: no data, no model, no network. Run with `pytest -q`."""
import math
import random

import numpy as np
import pytest

from leaddist import (CameraModel, SAFE_GAP_TABLE, blended_distance, fit_horizon, gap_status,
                      ground_distance, horizon_from_pitch, pitch_from_horizon, safe_gap_m, size_distance,
                      wheels_hidden)
from leaddist.detector import decode, letterbox_params, nms
from leaddist.geometry import ground_point
from leaddist.lead import pick_lead

W, H, F = 1164.0, 874.0, 910.0


def project_ground(cam, z):
    """Pixel row of a road point z metres ahead, by pinhole projection (independent of the code under test)."""
    p = cam.pitch
    forward = z * math.cos(p) + cam.height * math.sin(p)   # camera coordinates, along the optical axis
    down = cam.height * math.cos(p) - z * math.sin(p)
    return cam.height_px / 2 + F * down / forward


@pytest.mark.parametrize("horizon", [0.42, 0.5, 0.55])
@pytest.mark.parametrize("z", [6.0, 15.0, 30.0, 60.0])
def test_ground_distance_recovers_known_range(horizon, z):
    cam = CameraModel(W, H, F, horizon=horizon, height=1.3)
    row = project_ground(cam, z)
    box = (500.0, row - 80, 640.0, row)
    assert ground_distance(cam, box) == pytest.approx(z, rel=1e-6)


def test_lateral_position():
    cam = CameraModel(W, H, F, horizon=0.5, height=1.3)
    row = project_ground(cam, 20.0)
    x, z = ground_point(cam, W / 2 + 200, row)
    assert z == pytest.approx(20.0, rel=1e-6)
    assert x == pytest.approx(200 / F * 20.0, rel=1e-6)  # pitch 0 at horizon 0.5


def test_pitch_horizon_roundtrip_and_sign():
    for h in (0.4, 0.5, 0.6):
        p = pitch_from_horizon(h, H, F)
        assert horizon_from_pitch(p, H, F) == pytest.approx(h, abs=1e-9)
    assert pitch_from_horizon(0.5, H, F) == 0.0
    assert pitch_from_horizon(0.4, H, F) > 0       # horizon above the middle: camera looks down
    assert pitch_from_horizon(0.6, H, F) < 0


def test_at_or_above_horizon_has_no_ground_distance():
    cam = CameraModel(W, H, F, horizon=0.5, height=1.3)
    assert ground_distance(cam, (500, 300, 640, 0.5 * H)) is None
    assert ground_distance(cam, (500, 300, 640, 0.45 * H)) is None


def test_box_under_the_bonnet_line_is_rejected():
    cam = CameraModel(W, H, F, horizon=0.5, height=1.3)
    assert ground_distance(cam, (400, 700, 700, 0.98 * H)) is None


def test_size_distance():
    cam = CameraModel(W, H, F)
    # a 1.5 m car that is 60 px tall at f = 910 px is 22.75 m away
    assert size_distance(cam, (0, 100, 50, 160), 1.5) == pytest.approx(910 * 1.5 / 60)
    assert size_distance(cam, (0, 100, 50, 100.5), 1.5) is None


def test_blend_weights():
    assert blended_distance(20.0, 24.0) == (20.0, 1.0)
    d, w = blended_distance(40.0, 50.0)
    assert (d, w) == (50.0, 0.0)
    d, w = blended_distance(32.5, 40.0)
    assert w == pytest.approx(0.5) and d == pytest.approx(36.25)
    assert blended_distance(None, 33.0) == (33.0, 0.0)


def test_pitch_error_grows_with_range():
    """A 0.5 degree pitch error moves a far car much more than a near one (the reason for the blend)."""
    true = CameraModel(W, H, F, horizon=0.5, height=1.3)
    off = CameraModel(W, H, F, horizon=horizon_from_pitch(math.radians(0.5), H, F), height=1.3)
    errs = []
    for z in (10.0, 20.0, 40.0):
        row = project_ground(true, z)
        errs.append(abs(ground_distance(off, (0, row - 50, 100, row)) - z) / z)
    assert errs[0] < errs[1] < errs[2]


def test_wheels_hidden():
    far = (300, 300, 400, 380)
    near_covering = (250, 200, 450, 420)
    near_aside = (600, 200, 800, 420)
    assert wheels_hidden(far, [far, near_covering])
    assert not wheels_hidden(far, [far, near_aside])


def _samples(horizon_row, cam_h, n=40, spread=True, seed=1, noise=1.0):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        scale = rnd.uniform(15, 120) if spread else rnd.uniform(50, 55)   # px per metre
        out.append((scale, horizon_row + cam_h * scale + rnd.gauss(0, noise)))
    return out


def test_fit_horizon_finds_row_and_height():
    res = fit_horizon(_samples(0.47 * H, 1.3), 1.4, H)
    assert res is not None
    horizon, height = res
    assert horizon == pytest.approx(0.47, abs=0.01)
    assert height == pytest.approx(1.3, abs=0.05)


def test_fit_horizon_without_spread_keeps_height():
    res = fit_horizon(_samples(0.47 * H, 1.4, spread=False), 1.4, H)
    assert res is not None and res[1] is None
    assert res[0] == pytest.approx(0.47, abs=0.01)


def test_fit_horizon_needs_enough_agreeing_samples():
    assert fit_horizon(_samples(0.47 * H, 1.3, n=8), 1.4, H) is None
    assert fit_horizon(_samples(0.47 * H, 1.3, noise=60.0), 1.4, H) is None


def test_following_table_circular_38_2024():
    assert SAFE_GAP_TABLE == ((60.0, 35.0), (80.0, 55.0), (100.0, 70.0), (120.0, 100.0))
    assert safe_gap_m(59.9) is None
    assert safe_gap_m(60) == 35
    assert safe_gap_m(60.1) == 55
    assert safe_gap_m(80) == 55
    assert safe_gap_m(80.1) == 70
    assert safe_gap_m(100) == 70
    assert safe_gap_m(100.1) == 100
    assert safe_gap_m(120) == 100
    assert safe_gap_m(float("nan")) is None


def test_gap_status():
    assert gap_status(30, 70) == "too close"
    assert gap_status(60, 70) == "ok"
    assert gap_status(10, 40) == "n/a"
    assert gap_status(None, 90) == "n/a"


def test_decode_letterbox_and_nms():
    fw, fh = 1164, 874
    s, px, py, _, _ = letterbox_params(fw, fh)
    n = 20
    out = np.zeros((1, 14, n), dtype=np.float32)
    # anchor 0: a car, frame box (500, 400)-(600, 470) -> input px
    fb = (500, 400, 600, 470)
    ib = [fb[0] * s + px, fb[1] * s + py, fb[2] * s + px, fb[3] * s + py]
    out[0, :4, 0] = [(ib[0] + ib[2]) / 2, (ib[1] + ib[3]) / 2, ib[2] - ib[0], ib[3] - ib[1]]
    out[0, 4 + 2, 0] = 0.9
    # anchor 1: nearly the same box, lower score -> suppressed
    out[0, :4, 1] = out[0, :4, 0] + 1
    out[0, 4 + 2, 1] = 0.6
    # anchor 2: a traffic sign (class 9) -> dropped (not a road user)
    out[0, :4, 2] = [100, 100, 30, 30]
    out[0, 4 + 9, 2] = 0.95
    # anchor 3: below threshold
    out[0, :4, 3] = [300, 300, 40, 40]
    out[0, 4 + 0, 3] = 0.1
    dets = decode(out, fw, fh)
    assert len(dets) == 1 and dets[0]["cls"] == 2
    assert dets[0]["box"] == pytest.approx(fb, abs=1.0)
    with pytest.raises(ValueError):
        decode(np.zeros((14, 5)), fw, fh)
    assert len(nms([{"box": (0, 0, 10, 10), "cls": 2, "conf": .9}, {"box": (0, 0, 10, 10), "cls": 3, "conf": .8}])) == 2


def test_pick_lead_nearest_in_path():
    objs = [
        {"box": (560, 400, 600, 440), "cls": 2, "dist": 30.0, "focal": F},   # in path, far
        {"box": (570, 380, 610, 440), "cls": 2, "dist": 18.0, "focal": F},   # in path, near -> lead
        {"box": (900, 380, 1000, 440), "cls": 2, "dist": 10.0, "focal": F},  # next lane
        {"box": (570, 380, 610, 440), "cls": 0, "dist": 5.0, "focal": F},    # person: never lead
    ]
    assert pick_lead(objs, W)["dist"] == 18.0
    assert pick_lead([], W) is None

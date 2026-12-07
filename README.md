# monocular-lead-distance

Distance to the car in front, and to other road users, from a single camera. A BDD100K YOLO26n detector gives boxes; the distance comes from the box bottom on a flat road (camera height, focal length, horizon row) and, as a fallback, from the box height and a typical real height per class. The horizon is fitted from the detected cars themselves. The gap is then checked against the minimum following distance of Vietnam's Circular 38/2024/TT-BGTVT. The geometry is a small Python package with synthetic tests that run without data. This is an extraction of what the Gap Cat phone app does (Swift), and it only reports and warns; nothing brakes. **No accuracy number exists: no run had a ground-truth range, so accuracy is "not measured".**

## Demo

<!-- inline-videos -->
**Full 16-second clip with the overlay** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/e3592b8d-8c7a-40d8-bde9-7708388af5ba


[Full 16-second clip with the overlay](media/demo.mp4) (comma2k19 segment, 58 to 72 km/h from the CAN bus). Green boxes are cars with the distance in metres; the thick box is the lead car chosen by a simple in-path rule; "~" marks size-only (rough) estimates; the thin line is the fitted horizon. The top lines show the horizon, the lead distance with both estimates, the CAN speed and the Circular 38/2024 gap for that speed. In the clip the lead car closes from 28 m to 15 m at 58 to 72 km/h while the required gap is 55 m (the table has a 35 m row only at 60 km/h or less, 55 m above 60), so the status reads "too close". The distances are estimates; the camera height (1.3 m) is an assumption.

## Results

There is no ground truth, so there is no error table. What was measured is how the two estimators agree on the demo clip, plus the synthetic tests.[^1]

| Item | Value |
|---|---|
| Synthetic unit tests (ground distance recovers a known range at 4 ranges x 3 horizons; pitch/horizon round trip; size prior; blend; horizon fit; table; decode) | 27 passed |
| Demo clip: frames processed (10 per second, 16 s) | 160 |
| Frames with a fitted horizon | 156 |
| Frames with a lead car in the path | 154 |
| Car/truck/bus detections under 40 m with both estimates | 177 |
| Median relative difference ground plane vs size prior | 13.3% (max 227%) |
| Lead car only, median relative difference | 14.0% (150 frames) |
| Accuracy against a measured range (radar, lidar, tape) | not measured |
| Comparison with another monocular distance method or with openpilot's lead | not measured |

The 13% is disagreement between two estimates, not error: both can be wrong in the same direction (for example, a wrong camera height scales the ground estimate). Analytic expectations from the app notes, none verified against ground truth: 3 px error on the box bottom moves a car at 20 m by about 3%; a 0.5 degree pitch error moves it by about 13% at 20 m and grows with the square of the distance; the size prior is good to about +-10% for people (height spread) and worse for motorbikes (the box convention is unverified). This is why the app blends to the size prior beyond 25 to 40 m.[^2]

## What worked and what failed

Worked:
- Wheels-on-the-road distance fixed the case that size-only got wrong: a tall vehicle that the detector calls "car" (assumed 1.5 m) was put at 5.2 m instead of 9.5 m (app note, one observation).
- The horizon fitted from detections stayed within 0.448 to 0.459 of the image height for 156 frames on the demo clip, so the fit was stable there; whether it is right was not checked.
- Logging per-object distance, relative speed and time to collision for every road user in the phone app (format in `docs/obj_distance_notes.md`).

Failed or weak:
- On the demo, the two estimators disagree by up to 227% on single detections (usually small, far boxes where a few pixels at the box bottom is a large range error).
- The lead choice here is a plain corridor rule, not lane-aware; in a curve it can pick a car in the next lane. At 16 s in the clip it jumps from the near car to a car 50 m away when the near car leaves the corridor.
- Camera height and focal length are assumptions here (1.3 m and 910 px); a wrong height rescales every ground-plane distance.
- Person and two-wheeler distances are marked rough in the app; their accuracy is not measured.
- No iPhone or on-road verification of the app's drawing and logging was done (app notes).

## How it works

```mermaid
flowchart LR
  F[frame] --> D[YOLO26n BDD100K boxes]
  D --> H[fit_horizon: horizon row from cars]
  D --> G[ground_distance: box bottom, camera height, pitch]
  D --> S[size_distance: focal x real height / box height]
  H --> G
  G --> B[blended_distance: ground under 25 m, size beyond 40 m]
  S --> B
  B --> L[pick_lead]
  C[speed] --> R[Circular 38/2024 gap]
  L --> R
```

- Ground plane (`src/leaddist/geometry.py`): for the pixel (x, y) at the middle of the box bottom, `rx = (x - W/2) / f`, `ry = (y - H/2) / f`, pitch `p = atan((H/2 - horizon * H) / f)`, depth `= height / (sin p + ry cos p)`, forward distance `z = depth * (cos p - ry sin p)`. Rejected when the denominator is under 0.015 (at or above the horizon), when the box bottom is below 97% of the image height (bonnet) or when z is outside 0.5 to 80 m.
- Size prior: `f * real_height / box_height`, real heights person 1.65 m, rider 1.45, car 1.5, truck 3.0, bus 3.2, motorbike 1.1, bicycle 1.0.
- Blend: ground weight 1 under 25 m, 0 at 40 m and beyond, linear between. Not used when another box hides 60% or more of the wheels, and for riders.
- Horizon fit: on flat ground a vehicle's wheels row equals the horizon row plus camera height times (box height / real height). Over the last 8 s, whole-box cars and motorbikes give a line whose intercept is the horizon (Hoiem et al.). It needs 12 detections that agree to within 2% of the image height; with too little spread in size only the horizon is fitted.
- Following distance, Circular 38/2024/TT-BGTVT Article 11, dry straight clear road (`src/leaddist/following.py`):

| Speed | Minimum gap |
|---|---|
| 60 km/h | 35 m |
| over 60, up to 80 km/h | 55 m |
| over 80, up to 100 km/h | 70 m |
| over 100, up to 120 km/h | 100 m |

Below 60 km/h the app treats the rule as setting no number and stays silent. The values are the ones the app transcribed from the Circular; I did not re-read the official text for this release (unverified against the source).

openpilot lead: the phone app can use the lead of the openpilot driving model instead of the YOLO lead. The model's `lead` output slice (x, y, speed, acceleration at t = 0) gives the forward distance in x, valid between 1 m and 200 m, with a probability that the app keeps but does not gate on. That needs the openpilot model, which is not in this repo; see `docs/op_ribbon_lead_notes.md` and `docs/lead_lanes_notes.md`. No lead-distance number was measured for it either.

## How to run

Geometry and tests (numpy and pytest only):

```bash
pip install numpy==2.4.6 pytest==9.2.0
scripts/run_tests.sh          # prints "27 passed"
python3 -c "import sys; sys.path.insert(0,'src'); import leaddist; print(leaddist.safe_gap_m(70))"   # 55.0
```

Use the geometry directly:

```python
from leaddist import CameraModel, ground_distance, size_distance, blended_distance
cam = CameraModel(width=1164, height_px=874, focal=910, horizon=0.45, height=1.3)
box = (527, 374, 575, 411)                      # x1, y1, x2, y2 in pixels
blended_distance(ground_distance(cam, box), size_distance(cam, box, 1.5))
```

Demo (macOS, Core ML, needs a detector you export yourself):

```bash
pip install opencv-python==5.1.0 pillow==13.0.0 coremltools==9.0 numpy==2.4.6
# 1. get best.pt from https://huggingface.co/dronefreak/bdd100k-yolo26n (AGPL-3.0)
# 2. export it with Ultralytics to Core ML, raw head, input 544 x 960, fp16 (unverified here: I used an export made earlier)
python3 scripts/demo.py --video SEGMENT/video.mp4 --segment-dir SEGMENT --model BDD100K_YOLO26n.mlpackage \
    --out media/demo.mp4 --log results/demo_frames.jsonl --start 2 --seconds 16 --stride 2
python3 scripts/summarize.py results/demo_frames.jsonl
```

`SEGMENT` is a comma2k19 segment folder (video and CAN logs; the clip is chunk 1, segment `2018-07-27--06-03-57` number 3). Without `--segment-dir` the speed line and the gap check are left out.

Checked on 7 December 2026: the 27 tests pass with numpy 2.4.6 and pytest 9.2.0 (Python 3.11); the demo command above produced `media/demo.mp4` and `results/demo_frames.jsonl` with opencv-python 5.1.0, pillow 13.0.0 and coremltools 9.0 on macOS. The Ultralytics export step was not re-run (unverified).

## Checkpoints

None of our own; see `release/CHECKPOINTS.md`. The detector weights are third-party AGPL-3.0 and are not redistributed.

## Data and licences

comma2k19 (MIT, comma.ai) for the demo video and CAN speed; BDD100K for the detector's training data; the detector `dronefreak/bdd100k-yolo26n` (AGPL-3.0, Ultralytics); Circular 38/2024/TT-BGTVT for the gap table. Our code is MIT. Details in `NOTICE.md`.

## Limitations

- Flat-road assumption: slopes, bumps and pitching by the vehicle break the ground-plane distance. The horizon fit follows the pitch over seconds, not frame by frame.
- Distance is camera to the wheels' ground point of the box, without a bumper offset.
- Not tested on a Vietnamese street video in this repo (the available Vietnamese clips are third-party and are not included); the table and the phone app are Vietnam-specific, the demo is a US highway.
- The detector merges or splits boxes in dense traffic; occluded wheels are handled only by the 60% rule.
- The following-distance check uses the wheel-to-wheel gap as estimated here, not a bumper gap; it is a reminder, not a legal determination.

## Citation

- Schafer, H., Santana, E., Haden, A., Biasini, R. A Commute in Data: The comma2k19 Dataset. arXiv:1812.05752, 2018.
- Hoiem, D., Efros, A. A., Hebert, M. Putting Objects in Perspective. CVPR 2006 / IJCV 2008.
- Yu, F. et al. BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning. CVPR 2020.
- Ultralytics YOLO, https://github.com/ultralytics/ultralytics; checkpoint https://huggingface.co/dronefreak/bdd100k-yolo26n.
- comma.ai. openpilot. https://github.com/commaai/openpilot

[^1]: `results/demo_frames.jsonl`, `results/demo_summary.json` (produced here by `scripts/demo.py` and `scripts/summarize.py`); tests in `tests/test_geometry.py`. Original app notes: `docs/OBJ_DISTANCE_STATE.md` (copied to `docs/obj_distance_notes.md`), `docs/LEAD_LANES_STATE.md` (copied to `docs/lead_lanes_notes.md`).
[^2]: `docs/OBJ_DISTANCE_STATE.md` section "Distance method" (analytic, marked UNVERIFIED there); table source `ios/DistanceCamera/WarningRules.swift` and `ios/README.md` (Warning screen reference).

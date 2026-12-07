# Per-object distance and the GAPCAT_OBJ log (4/12/2026, branch feat/obj-distance, from feat/loop-v1 build 900)

Request: "does YOLO26n have the pedestrian or human label? also calculate distance to them." Answer: yes. The BDD100K
YOLO26n package has 0 person, 1 rider, 2 car, 3 truck, 4 bus, 5 train, 6 motor, 7 bike, 8 traffic light, 9 traffic sign.
The app already detected, tracked and measured every one of the road-user classes; it only never drew, logged or listed
people. This change logs and draws them. It does not touch the FCW decision or the distance warning.

## 0. What each stage keeps (file:line, build 900)

| class | Detector decode (Detector.swift:156, classMap Geometry.swift:23 + Detector.swift:69) | scene filter + cross-class NMS (Geometry.swift:88, family Geometry.swift:30) | tracker (BEVWorld, `isSceneObject` Geometry.swift:27) | distance (CameraController.swift:2187-2200) | lead / FCW candidate (`isFollowingTarget` Geometry.swift:26; CameraController.swift:2320) | drawn (before) |
|---|---|---|---|---|---|---|
| 0 person | kept | kept (family 0 with rider) | tracked | wheels (ground plane) to 25 m, blended to size prior 1.65 m by 40 m | dropped: never lead, never in the FCW in-path gate (CameraController.swift:2562-2563 needs a selection index) | box only if the engineer layer drew it; no label |
| 1 rider | kept | kept (family 0) | tracked | size prior 1.45 m only (wheels skipped, CameraController.swift:2192: box ends at the knees) | dropped | same |
| 2 car | kept | kept (family 1) | tracked | wheels, else size 1.5 m | lead candidate | target box + English label |
| 3 truck | kept | kept (family 1) | tracked | wheels, else size 3.0 m | lead candidate | same |
| 4 bus | kept | kept (family 1) | tracked | wheels, else size 3.2 m | lead candidate | same |
| 5 train | DROPPED at decode (not in classMap) | n/a | n/a | n/a | n/a | n/a |
| 6 motorbike | kept | kept (family 3 with bicycle) | tracked | wheels, else size 1.1 m | lead candidate | target box + English label |
| 7 bicycle | kept | kept (family 3) | tracked | wheels, else size 1.0 m | lead candidate | same |
| 8 traffic light | kept at decode, split out at CameraController.swift:2141 (LiveState, light reader) | n/a | n/a | n/a | n/a | n/a |
| 9 traffic sign | kept at decode, goes to the speed-limit reader (alertInput.signBoxes) | dropped (not a scene object) | n/a | n/a | n/a | n/a |

Other stages: confidence threshold = Settings vehicleConfidence, default 0.25 (CameraController.swift:183), one threshold for every class.
NMS: per-class IoU 0.7 (Geometry.swift:54, argmax class per anchor first, Detector.swift:150-156), so a train anchor is lost, not re-labelled.
Alert class names: AlertSources.swift:25 maps 0 pedestrian, 1/6/7 motorbike, 3 truck, 4 bus, else car; Vietnamese names WarningRules.swift:125-131
(WarningPhrase.roadUser: Người đi bộ, Xe máy, Ô tô, Xe tải, Xe buýt, Xe đạp). DrivingChrome.swift has no class names (only "Xe ở xa phía trước"), so the names come from WarningPhrase.
Crossing people / two-wheelers into our path (AlertSources.swift:40) only run from the tracker in the Minimal layer; the lead rule never sees people.
Note: the sideways filter and oncoming filter apply to selection only, not to the new log.

## 1. Distance method (unchanged code, now logged for every object)

For every box of class 0,1,2,3,4,6,7 (conf >= vehicleConfidence) with a distance:
- ground plane from the box bottom edge with the app's camera height and horizon (BEVWorld.wheelsDistance), used while the horizon is sure and the
  bottom edge is not hidden or under the bonnet; weight 1 under 25 m, 0 at 40 m, then
- size prior: focal x class height / box height (person 1.65 m, rider 1.45, motorbike 1.1, bicycle 1.0, car 1.5, truck 3.0, bus 3.2).
- Riders: size only. The tracker may replace the size part by the track's own learned height (BEVWorld.measuredDistance).
- The log `d` is camera-to-object, without the bumper offset the HUD subtracts.

Expected error (analytic, UNVERIFIED: no ground-truth run in this change): size prior: person height 1.5-1.9 m (+-10%), so +-10% plus box height jitter
(+-3 px: 1.5% at 10 m, 5% at 30 m for a person). Ground plane: 3 px bottom edge error moves 20 m by ~0.6 m (3%, tested), but a 0.5 degree pitch/horizon error
is ~13 px at f=1500 px: ~2.7 m at 20 m (13%), growing with the square of the distance; hence the blend to size beyond 25 m.
Two-wheelers: bicycle and motorbike boxes vary (a motorbike box that includes the rider is ~1.7 m tall, not 1.1 m: size distance too short by up to 35%, UNVERIFIED which BDD box convention YOLO26n learned).
Conservative choice: people and two-wheelers are always `rough=1` and drawn with "~"; cars/trucks/buses are rough only when the box is cut by the
picture edge (2 px), under 20 px tall, or size-only beyond 40 m.

## 2. Drawing

CameraController.swift `extraLabelled` / `placedLabels`: people, riders, motorbikes and bicycles that are not the target, confidence >= 50%, within 40 m,
nearest 5, get a box and "Người đi bộ ~12 m" / "Xe máy ~8 m" / "Xe đạp ~6 m" (13 pt semibold, white on a 55% black band, no all caps). Targets keep their
rank colours; their label name is now the Vietnamese one for these classes. Not verified on a screen (no simulator / device run). The other cars/trucks/buses are drawn as before (target only).

## 3. GAPCAT_OBJ log (ObjDistance.swift, ObjLog)

File: Application Support/Diagnostics/obj.log (+ obj.log.1 after rotation). Not perf.log (PerfFileLog opens/closes the file per line and deletes at 256 KB).
One line per YOLO frame (every pipeline frame while YoloRole.signsOnly is false), key=value header and a JSON array:

    GAPCAT_OBJ t=1234.568 wall=2026-12-04T11:46:00.123Z ego_v=8.3 ego_src=gps fcw_model=r3h fcw_risk=0.123 objs=[{"id":12,"cls":"person","x1":0.412,"y1":0.500,"x2":0.430,"y2":0.610,"d":14.2,"rough":1,"vrel":null,"ttc":null,"lead":0},...]

- `t` seconds, 3 decimals. Live: monotonic uptime (CACurrentMediaTime) at the start of frame processing = the same clock as the `t=` added to `GAPCAT_FCW avail=...` lines
  (CameraController.logFcwAvail, every 5 s, live only). Video playback: the video's own PTS (stamp.capturePTS), not uptime. In playback the GAPCAT_FCW avail line is not written; `fcw_risk` in the OBJ line carries the model's risk.
- `wall` ISO 8601 UTC with milliseconds (log time). `ego_v` m/s or `na`; `ego_src` gps | op (openpilot estimate) | sim (library clip's set speed) | none.
- `fcw_model` = learnedModel.active id, or `off` when FCWFeature is off; `fcw_risk` = the learned risk used on this frame, else `na`.
- objs: up to 12 nearest. id = world-tracker id (-1 untracked); x1..y2 normalised to the upright, levelled frame (0..1, top-left origin); d metres; rough 0/1;
  vrel = relative speed along the road in m/s (negative = closing), only after the track matched 6 times, else null; ttc = lead: the FCW box-growth TTC when finite, else d/-vrel; other objects: d/-vrel when closing faster than 0.5 m/s, else null (kinematic, UNVERIFIED);
  lead = 1 for the car the YOLO lead rule chose (never set when the lead source is openpilot).
- Parser: `ObjDistance.parse(line)` (tolerates a leading timestamp); format and parser are tested.
- Cost: ~110 bytes per object + ~130 header; 6 objects ~ 0.8 KB/line. At 5 lines/s: ~4 KB/s = ~240 KB/min = ~14 MB/h (UNVERIFIED rate; the pipeline rate is the user's setting). Empty frames: at most one line/s.
  Writes are buffered on a utility queue, flushed once a second with a kept-open file handle. Rotation at 8 MB (obj.log -> obj.log.1, the older .1 dropped): at most 16 MB on disk, newest ~1 hour at the estimate above.

## Not done / open

- No device or simulator run: compile checked with `swiftc -typecheck` against the iphonesimulator SDK (only error: the generated CoreML class VehicleHeading, which Xcode creates at build time); the drawing was not looked at.
- Accuracy of person / motorbike distance not measured (needs clips with known ranges).
- Per-class danger decision (human, truck, car, bus, bike feeding danger) deliberately not touched.
- run_all.sh full run not repeated here beyond the suites named in the report.

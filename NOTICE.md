# Third-party work and data

Our own code in `src/`, `scripts/` and `tests/` is MIT (see `LICENSE`).

| Item | Licence | Use here |
|---|---|---|
| YOLO26n BDD100K checkpoint `dronefreak/bdd100k-yolo26n`, https://huggingface.co/dronefreak/bdd100k-yolo26n, trained with Ultralytics, https://github.com/ultralytics/ultralytics | AGPL-3.0 | The demo detector. **Weights, exports and Ultralytics code are not in this repo and not redistributed.** `src/leaddist/detector.py` is our own decode and NMS of the raw output (about 60 lines) and contains no Ultralytics code. If you distribute a program that includes these weights or Ultralytics code, AGPL-3.0 applies to you. |
| comma2k19 (Schafer et al., comma.ai), https://github.com/commaai/comma2k19 | MIT | One 16-second excerpt of segment `2018-07-27--06-03-57` (chunk 1, segment 3) with CAN speed, rendered with an overlay in `media/` |
| openpilot (comma.ai), https://github.com/commaai/openpilot | MIT | Its driving model's lead output is the second lead source of the phone app; no openpilot code or model is in this repo (see `docs/op_ribbon_lead_notes.md`) |
| BDD100K (Yu et al.) | BDD100K licence (non-commercial research use) | training data of the detector weights |
| Hoiem, Efros, Hebert, "Putting Objects in Perspective", IJCV 2008 (CVPR 2006) | paper | The idea behind `fit_horizon`: horizon and camera height from the heights of road users |
| Circular 38/2024/TT-BGTVT (Vietnam Ministry of Transport), Article 11 | public law text | The four-row following-distance table in `src/leaddist/following.py`, as transcribed in the phone app; not re-read against the official text for this repo |

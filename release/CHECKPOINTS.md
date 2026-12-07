# Checkpoints

This project trains nothing. The distance geometry has no weights. Nothing is released here.

The demo uses a third-party detector: the BDD100K YOLO26n checkpoint `best.pt` of `dronefreak/bdd100k-yolo26n` on
Hugging Face (AGPL-3.0), exported to Core ML (raw head, input 960 x 544, output `[1, 14, 10710]`).

| Item | Local source | Size | sha256 | Format | What it is | Publishable |
|---|---|---|---|---|---|---|
| BDD100K YOLO26n, Core ML export | `BDD100K_YOLO26n.mlpackage` in the author's app checkout (not in this repo) | 4.8 MB package; `weight.bin` is the weights file | `weight.bin`: `0ca0c65c5f239cc6e0623e4c5c01ced3584a763fc2b8539a787fdff14a133e43` | Core ML mlpackage, fp16 | Third-party detector, classes person, rider, car, truck, bus, train, motor, bike, traffic light, traffic sign | No. AGPL-3.0 weights and export are not redistributed. Get the weights from https://huggingface.co/dronefreak/bdd100k-yolo26n and export them yourself (README, "How to run"). |

The source `best.pt` (sha256 `eb100fbb28fbe9d160cfffdd8aed297a8ae78a85f7112445a5d77deb48c5131f`, pinned at the Hugging Face
revision named in the app's export script) is not on this Mac in a path I checked; the hash is quoted from that script (unverified here).

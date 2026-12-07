#!/usr/bin/env python3
"""Summarise a demo log (jsonl from scripts/demo.py): lead coverage and how far the two distance estimates
(ground plane and size prior) agree. This is agreement between two estimates, NOT accuracy: there is no
ground-truth range in the data."""
import json
import statistics as st
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "results/demo_frames.jsonl"
rows = [json.loads(line) for line in open(path)]
lead = [(r["t"], o) for r in rows for o in r["objs"] if o["lead"]]
both = [o for r in rows for o in r["objs"] if o["ground"] and o["dist"] < 40 and o["cls"] in ("car", "truck", "bus")]
rel = [abs(o["ground"] - o["size"]) / o["size"] for o in both]
lead_rel = [abs(o["ground"] - o["size"]) / o["size"] for _, o in lead if o["ground"]]
summary = {
    "frames": len(rows),
    "frames_with_horizon_fit": sum(r["fit"] for r in rows),
    "frames_with_lead": len({t for t, _ in lead}),
    "speed_kmh_min_max": [round(min(r["speed_kmh"] for r in rows), 1), round(max(r["speed_kmh"] for r in rows), 1)],
    "object_frames_with_both_estimates_under_40m": len(both),
    "median_rel_diff_ground_vs_size": round(st.median(rel), 3),
    "max_rel_diff_ground_vs_size": round(max(rel), 3),
    "lead_frames_with_both_estimates": len(lead_rel),
    "lead_median_rel_diff_ground_vs_size": round(st.median(lead_rel), 3),
    "lead_distance_first_last_m": [round(lead[0][1]["dist"], 1), round(lead[-1][1]["dist"], 1)],
}
print(json.dumps(summary, indent=1))

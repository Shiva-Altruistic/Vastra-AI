import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
CAND = ROOT / "MICA_MHR_SHORTER_ROUTES_V1"
REPORT = CAND / "GEOMETRIC_VALIDATION_V1" / "geometric_validation_report.json"

with open(REPORT) as f:
    report = json.load(f)

with open(CAND / "segment_route_comparison.csv", newline="") as f:
    rows = list(csv.DictReader(f))

counts = [int(r["path_point_count"]) for r in rows]
offsets = np.cumsum([0] + [n - 1 for n in counts])

def locate_line(global_index):
    for i in range(30):
        if offsets[i] <= global_index < offsets[i + 1]:
            return i, global_index - offsets[i]
    return None, None

print("\nSELF-INTERSECTION CANDIDATES")
pairs = report["self_intersection_screen"]["intersection_candidates"]

for p in pairs:
    i, ei = locate_line(p["line_segment_a"])
    j, ej = locate_line(p["line_segment_b"])
    print(
        f"line {p['line_segment_a']} (segment {i}, edge {ei}) "
        f"<-> line {p['line_segment_b']} (segment {j}, edge {ej}) "
        f"| distance={p['distance_mm']:.6f} mm"
    )

print("\nCLOSE PAIRS UNDER 2 MM")
for p in report["self_intersection_screen"]["close_pairs"]:
    i, ei = locate_line(p["line_segment_a"])
    j, ej = locate_line(p["line_segment_b"])
    print(
        f"segment {i}, edge {ei} <-> segment {j}, edge {ej} "
        f"| distance={p['distance_mm']:.4f} mm"
    )

print("\nLARGEST JOIN DIRECTION CHANGES")
angles = report["join_smoothness"]["per_join"]
angles = sorted(
    [x for x in angles if x["direction_change_degrees"] is not None],
    key=lambda x: x["direction_change_degrees"],
    reverse=True,
)
for x in angles[:15]:
    print(
        f"target {x['target']:02d}: "
        f"{x['direction_change_degrees']:.2f} degrees"
    )

print("\nSEGMENT LENGTHS")
for r in rows:
    print(
        f"{int(r['segment']):02d}: "
        f"{float(r['new_surface_arc_mm']):.2f} mm "
        f"(V4 {float(r['original_v4_arc_mm']):.2f} mm)"
    )

candidate = np.load(CAND / "shorter_route_candidate_points.npy")
edge_lengths = np.linalg.norm(np.diff(candidate, axis=0), axis=1) * 1000

print("\nPOLYLINE EDGE DIAGNOSTICS")
print("Total edges:", len(edge_lengths))
print("Edges below 0.001 mm:", int(np.sum(edge_lengths < 0.001)))
print("Minimum edge length:", float(edge_lengths.min()), "mm")
print("Maximum edge length:", float(edge_lengths.max()), "mm")
print("Edges below 0.1 mm:", int(np.sum(edge_lengths < 0.1)))

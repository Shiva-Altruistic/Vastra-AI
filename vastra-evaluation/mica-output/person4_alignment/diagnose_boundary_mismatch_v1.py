import csv
import json
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
BASE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"
OUT = BASE / "BOUNDARY_CORRESPONDENCE_V1"

mica_obj = list(Path("vastra-evaluation/mica-output").rglob(
    "mica_head_person4_fresh_aligned.obj"
))[0]

import trimesh
mica = trimesh.load(mica_obj, force="mesh", process=False)
mica_vertices = np.asarray(mica.vertices, dtype=float)

boundary_ids = np.load(list(Path("vastra-evaluation/mica-output").rglob(
    "mica_lower_boundary_ordered_indices.npy"
))[0]).astype(int)

mica_boundary = mica_vertices[boundary_ids]

targets = np.load(
    ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"
).astype(float)

if len(mica_boundary) != 30 or len(targets) != 30:
    raise ValueError("Expected 30 MICA boundary points and 30 optimized targets.")

# Direct indexed correspondence, preserving target_id order.
paired_dist = np.linalg.norm(targets - mica_boundary, axis=1)

# Independent nearest-point distances.
tree = cKDTree(mica_boundary)
nearest_dist, nearest_idx = tree.query(targets)

# Compare original and optimized segment lengths.
mica_lengths = np.linalg.norm(
    np.roll(mica_boundary, -1, axis=0) - mica_boundary, axis=1
)
target_lengths = np.linalg.norm(
    np.roll(targets, -1, axis=0) - targets, axis=1
)

ratios = target_lengths / np.maximum(mica_lengths, 1e-12)

rows = []
for i in range(30):
    rows.append({
        "target_id": i,
        "mica_boundary_vertex_id": int(boundary_ids[i]),
        "paired_distance_mm": float(paired_dist[i] * 1000),
        "nearest_mica_boundary_id": int(nearest_idx[i]),
        "nearest_mica_distance_mm": float(nearest_dist[i] * 1000),
        "mica_segment_length_mm": float(mica_lengths[i] * 1000),
        "optimized_segment_length_mm": float(target_lengths[i] * 1000),
        "segment_length_ratio": float(ratios[i]),
    })

with (OUT / "per_target_boundary_mismatch_v1.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

report = {
    "direct_indexed_pairing": {
        "mean_mm": float(paired_dist.mean() * 1000),
        "median_mm": float(np.median(paired_dist) * 1000),
        "p95_mm": float(np.percentile(paired_dist, 95) * 1000),
        "max_mm": float(paired_dist.max() * 1000),
    },
    "nearest_boundary_pairing": {
        "mean_mm": float(nearest_dist.mean() * 1000),
        "median_mm": float(np.median(nearest_dist) * 1000),
        "max_mm": float(nearest_dist.max() * 1000),
    },
    "segment_length_ratio": {
        "min": float(ratios.min()),
        "median": float(np.median(ratios)),
        "max": float(ratios.max()),
        "segments_over_1_25": int(np.sum(ratios > 1.25)),
        "segments_under_0_80": int(np.sum(ratios < 0.80)),
    },
    "largest_paired_mismatches": sorted(
        rows, key=lambda r: r["paired_distance_mm"], reverse=True
    )[:10],
}

(OUT / "per_target_boundary_mismatch_v1.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== PER-TARGET BOUNDARY MISMATCH ==========")
print("Direct indexed pairing:")
for k, v in report["direct_indexed_pairing"].items():
    print(f"  {k}: {v:.3f}")

print("\nNearest boundary pairing:")
for k, v in report["nearest_boundary_pairing"].items():
    print(f"  {k}: {v:.3f}")

print("\nSegment length ratio:")
for k, v in report["segment_length_ratio"].items():
    print(f"  {k}: {v}")

print("\nLargest 10 paired mismatches:")
for r in report["largest_paired_mismatches"]:
    print(
        f"Target {r['target_id']:2d}: "
        f"{r['paired_distance_mm']:7.3f} mm | "
        f"segment ratio {r['segment_length_ratio']:.3f}"
    )

print("\nCSV:", OUT / "per_target_boundary_mismatch_v1.csv")
print("JSON:", OUT / "per_target_boundary_mismatch_v1.json")

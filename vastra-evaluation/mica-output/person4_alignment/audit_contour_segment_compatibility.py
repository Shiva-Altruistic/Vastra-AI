import json
import numpy as np
import pandas as pd
import trimesh

from pathlib import Path

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
OPT = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
CONTOUR = ROOT / "MICA_MHR_CONTINUOUS_CONTOUR_V1"
OUT = CONTOUR / "SEGMENT_COMPATIBILITY"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(V4) as z:
    route = z["route_points"].astype(float)

with np.load(CONTOUR / "continuous_contour_v1.npz") as z:
    contour = z["contour_points"].astype(float)

targets = np.load(OPT / "optimized_30_targets.npy")

boundary = np.load(
    ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
)

mica = trimesh.load(
    ROOT / "mica_head_person4_fresh_aligned.obj",
    force="mesh",
    process=False
)

source = np.asarray(mica.vertices)[boundary]

# Original MICA boundary edge lengths.
source_lengths = np.linalg.norm(
    np.roll(source, -1, axis=0) - source, axis=1
) * 1000

# Locate each optimized waypoint on the extracted contour.
# These are exact route-derived waypoints.
from scipy.spatial import cKDTree

tree = cKDTree(contour)
dist, indices = tree.query(targets)

if np.max(dist) > 1e-7:
    raise RuntimeError(
        f"Waypoint not found on contour. Maximum error: {dist.max()*1000} mm"
    )

indices = indices.astype(int)

# Unwrap cyclic indices in MICA boundary order.
for i in range(1, len(indices)):
    while indices[i] <= indices[i-1]:
        indices[i] += len(contour)-1

# Contour is explicitly closed; exclude duplicate endpoint in cyclic indexing.
unique_count = len(contour)-1

if indices[-1] >= unique_count:
    indices[-1] -= unique_count

# Calculate actual contour arc length between corresponding waypoints.
segment_lengths = []
segment_point_counts = []

for i in range(30):
    start = int(indices[i])
    end = int(indices[(i+1) % 30])

    if i == 29:
        end += unique_count

    length = 0.0
    count = 0

    for j in range(start, end):
        a = contour[j % unique_count]
        b = contour[(j+1) % unique_count]
        length += np.linalg.norm(b-a)
        count += 1

    segment_lengths.append(length*1000)
    segment_point_counts.append(count)

segment_lengths = np.asarray(segment_lengths)

ratios = segment_lengths / np.maximum(source_lengths, 1e-9)

df = pd.DataFrame({
    "boundary_index": np.arange(30),
    "mica_vertex_id": boundary,
    "source_boundary_edge_mm": source_lengths,
    "continuous_surface_arc_mm": segment_lengths,
    "surface_arc_stretch_ratio": ratios,
    "surface_arc_stretch_percent": (ratios-1)*100,
    "contour_route_points": segment_point_counts
})

df.to_csv(OUT / "segment_compatibility.csv", index=False)

report = {
    "source_boundary_perimeter_mm": float(source_lengths.sum()),
    "continuous_contour_perimeter_mm": float(segment_lengths.sum()),
    "total_perimeter_difference_mm": float(
        segment_lengths.sum()-source_lengths.sum()
    ),
    "overall_ratio": float(segment_lengths.sum()/source_lengths.sum()),
    "surface_arc_stretch": {
        "min": float(ratios.min()),
        "median": float(np.median(ratios)),
        "max": float(ratios.max()),
        "segments_over_1_25": int(np.sum(ratios>1.25)),
        "segments_over_1_50": int(np.sum(ratios>1.50)),
        "segments_under_0_75": int(np.sum(ratios<0.75))
    }
}

(OUT / "segment_compatibility_report.json").write_text(
    json.dumps(report, indent=2)
)

print("SEGMENT COMPATIBILITY REPORT")
print(json.dumps(report, indent=2))

print("\nLargest surface arc stretches:")
print(df.nlargest(10, "surface_arc_stretch_ratio").to_string(index=False))

print("\nSaved:", OUT)

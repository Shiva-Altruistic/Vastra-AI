import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4_DIR = ROOT / "CONSTRAINED_SURFACE_PATHS_V4"
OPT_DIR = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
CAND_DIR = ROOT / "MICA_MHR_SHORTER_ROUTES_V1"
OUT = CAND_DIR / "GEOMETRIC_VALIDATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
SAMPLE_SPACING_MM = 1.0
CENTROID_CANDIDATES = 128
SELF_INTERSECTION_TOL_MM = 0.25
CLEARANCE_WARNING_MM = 2.0


def load(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return path


data = np.load(load(V4_DIR / "surface_paths_v4.npz"))
vertices = np.asarray(data["refined_vertices"], dtype=np.float64)
faces = np.asarray(data["refined_faces"], dtype=np.int64)

targets = np.asarray(
    np.load(load(OPT_DIR / "optimized_30_targets.npy")),
    dtype=np.float64,
)
candidate = np.asarray(
    np.load(load(CAND_DIR / "shorter_route_candidate_points.npy")),
    dtype=np.float64,
)

with open(load(CAND_DIR / "segment_route_comparison.csv"), newline="") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 30 or targets.shape != (30, 3):
    raise ValueError("Expected 30 segment records and 30 targets.")

counts = [int(r["path_point_count"]) for r in rows]
if any(n < 2 for n in counts):
    raise ValueError("A segment contains fewer than two path points.")

# Reconstruct each segment from the concatenated candidate.
paths = []
cursor = 0
for i, n in enumerate(counts):
    start = cursor if i == 0 else cursor - 1
    end = start + n
    path = candidate[start:end]
    if len(path) != n:
        raise ValueError(
            f"Segment {i} reconstruction failed: expected {n}, got {len(path)}"
        )
    paths.append(path)
    cursor = end

if cursor != len(candidate):
    raise ValueError(
        f"Candidate indexing mismatch: consumed {cursor}, "
        f"candidate contains {len(candidate)} points"
    )

# Validate every segment endpoint against its optimized target.
endpoint_errors = []
for i, path in enumerate(paths):
    j = (i + 1) % 30
    endpoint_errors.append({
        "segment": i,
        "start_error_mm": float(np.linalg.norm(path[0] - targets[i]) * MM),
        "end_error_mm": float(np.linalg.norm(path[-1] - targets[j]) * MM),
    })

endpoint_values = np.array([
    max(r["start_error_mm"], r["end_error_mm"])
    for r in endpoint_errors
])

# Sample all contour edges at <= 1 mm spacing.
sampled = []
for path in paths:
    for a, b in zip(path[:-1], path[1:]):
        length_mm = np.linalg.norm(b - a) * MM
        n = max(1, int(np.ceil(length_mm / SAMPLE_SPACING_MM)))
        for k in range(n):
            t = k / n
            sampled.append(a * (1 - t) + b * t)
    # Segment endpoint is included by the next segment start.
sampled.append(paths[-1][-1])
sampled = np.asarray(sampled)

# Exact closest-point calculation on a shortlist of nearby mesh triangles.
triangles = vertices[faces]
centroids = triangles.mean(axis=1)
tree = cKDTree(centroids)

surface_distances_mm = []
for start in range(0, len(sampled), 500):
    batch = sampled[start:start + 500]
    k = min(CENTROID_CANDIDATES, len(faces))
    _, ids = tree.query(batch, k=k)
    ids = np.asarray(ids)
    if ids.ndim == 1:
        ids = ids[:, None]

    batch_triangles = triangles[ids.reshape(-1)].reshape(
        len(batch), ids.shape[1], 3, 3
    )
    batch_points = np.repeat(batch[:, None, :], ids.shape[1], axis=1)

    closest = trimesh.triangles.closest_point(
        batch_triangles.reshape(-1, 3, 3),
        batch_points.reshape(-1, 3),
    ).reshape(len(batch), ids.shape[1], 3)

    distances = np.linalg.norm(
        closest - batch[:, None, :], axis=2
    )
    surface_distances_mm.extend(
        distances.min(axis=1) * MM
    )

surface_distances_mm = np.asarray(surface_distances_mm)

# Flatten the closed contour into individual line segments.
line_segments = []
for path in paths:
    line_segments.extend(
        np.stack([path[:-1], path[1:]], axis=1)
    )
line_segments = np.asarray(line_segments)
a = line_segments[:, 0]
b = line_segments[:, 1]

# Segment-to-segment minimum distance.
# Uses clamped closest points on two finite 3D segments.
def segment_distance(p1, q1, p2, q2):
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2

    aa = np.dot(u, u)
    bb = np.dot(u, v)
    cc = np.dot(v, v)
    dd = np.dot(u, w)
    ee = np.dot(v, w)
    denom = aa * cc - bb * bb
    eps = 1e-14

    if aa < eps and cc < eps:
        return float(np.linalg.norm(p1 - p2))
    if aa < eps:
        s = 0.0
        t = np.clip(ee / cc, 0.0, 1.0)
    elif cc < eps:
        t = 0.0
        s = np.clip(-dd / aa, 0.0, 1.0)
    else:
        s = np.clip((bb * ee - cc * dd) / denom, 0.0, 1.0) if denom > eps else 0.0
        t = (bb * s + ee) / cc
        if t < 0.0:
            t = 0.0
            s = np.clip(-dd / aa, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = np.clip((bb - dd) / aa, 0.0, 1.0)

    c1 = p1 + s * u
    c2 = p2 + t * v
    return float(np.linalg.norm(c1 - c2))


# Exclude segments that share a contour endpoint.
# Include the closing adjacency between the last and first edges.
n_lines = len(line_segments)
min_clearance = float("inf")
close_pairs = []
intersection_pairs = []

for i in range(n_lines):
    mid_i = (a[i] + b[i]) * 0.5
    radius_i = np.linalg.norm(b[i] - a[i]) * 0.5

    for j in range(i + 1, n_lines):
        if j == i + 1 or (i == 0 and j == n_lines - 1):
            continue

        mid_j = (a[j] + b[j]) * 0.5
        radius_j = np.linalg.norm(b[j] - a[j]) * 0.5

        # Cheap lower bound before exact segment distance.
        center_distance = np.linalg.norm(mid_i - mid_j)
        if (center_distance - radius_i - radius_j) * MM > CLEARANCE_WARNING_MM:
            continue

        distance_mm = segment_distance(a[i], b[i], a[j], b[j]) * MM
        min_clearance = min(min_clearance, distance_mm)

        if distance_mm < CLEARANCE_WARNING_MM:
            close_pairs.append({
                "line_segment_a": i,
                "line_segment_b": j,
                "distance_mm": distance_mm,
            })
        if distance_mm < SELF_INTERSECTION_TOL_MM:
            intersection_pairs.append({
                "line_segment_a": i,
                "line_segment_b": j,
                "distance_mm": distance_mm,
            })

if min_clearance == float("inf"):
    min_clearance = None

# Direction changes at each of the 30 optimized target joins.
join_angles = []
for i in range(30):
    prev_path = paths[(i - 1) % 30]
    next_path = paths[i]

    incoming = prev_path[-1] - prev_path[-2]
    outgoing = next_path[1] - next_path[0]

    ni = np.linalg.norm(incoming)
    no = np.linalg.norm(outgoing)
    if ni < 1e-12 or no < 1e-12:
        angle = None
    else:
        cosine = np.clip(np.dot(incoming, outgoing) / (ni * no), -1, 1)
        angle = float(np.degrees(np.arccos(cosine)))

    join_angles.append({"target": i, "direction_change_degrees": angle})

valid_angles = np.array([
    x["direction_change_degrees"]
    for x in join_angles
    if x["direction_change_degrees"] is not None
])

# Local turning angles along the full contour polyline.
directions = np.diff(candidate, axis=0)
norms = np.linalg.norm(directions, axis=1)
valid = norms > 1e-12
directions = directions[valid] / norms[valid, None]

local_angles = []
for x, y in zip(directions[:-1], directions[1:]):
    local_angles.append(
        np.degrees(np.arccos(np.clip(np.dot(x, y), -1, 1)))
    )
local_angles = np.asarray(local_angles)

# Segment length totals.
segment_lengths = np.array([
    float(r["new_surface_arc_mm"]) for r in rows
])
source_chords = np.array([
    float(r["target_chord_mm"]) for r in rows
])

report = {
    "mesh": {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
    },
    "contour": {
        "point_count": int(len(candidate)),
        "segment_count": int(len(paths)),
        "closed_loop_endpoint_gap_mm": float(
            np.linalg.norm(candidate[0] - candidate[-1]) * MM
        ),
        "length_from_segment_records_mm": float(segment_lengths.sum()),
        "target_chord_perimeter_mm": float(source_chords.sum()),
        "length_over_mica_boundary_ratio": (
            float(segment_lengths.sum()) / 678.0687824387876
        ),
    },
    "target_endpoint_validation": {
        "max_endpoint_error_mm": float(endpoint_values.max()),
        "mean_endpoint_error_mm": float(endpoint_values.mean()),
        "all_within_0_1mm": bool(np.all(endpoint_values < 0.1)),
        "per_segment": endpoint_errors,
    },
    "surface_adherence": {
        "sample_count": int(len(sampled)),
        "sample_spacing_mm_max": SAMPLE_SPACING_MM,
        "distance_mean_mm": float(surface_distances_mm.mean()),
        "distance_median_mm": float(np.median(surface_distances_mm)),
        "distance_p95_mm": float(np.percentile(surface_distances_mm, 95)),
        "distance_max_mm": float(surface_distances_mm.max()),
        "samples_over_0_1mm": int(np.sum(surface_distances_mm > 0.1)),
        "samples_over_1mm": int(np.sum(surface_distances_mm > 1.0)),
        "note": (
            "Closest points were searched among the 128 nearest triangle "
            "centroids per sample; this is a strong local check, not a "
            "formal global closest-point proof."
        ),
    },
    "self_intersection_screen": {
        "non_adjacent_line_segment_count": int(n_lines),
        "minimum_non_adjacent_clearance_mm": min_clearance,
        "pairs_below_2mm": len(close_pairs),
        "pairs_below_0_25mm": len(intersection_pairs),
        "close_pairs": sorted(
            close_pairs, key=lambda x: x["distance_mm"]
        )[:30],
        "intersection_candidates": intersection_pairs,
        "note": (
            "Non-adjacent polyline segment proximity screen. A distance "
            "below tolerance is an intersection candidate requiring review."
        ),
    },
    "join_smoothness": {
        "join_count": int(len(valid_angles)),
        "mean_direction_change_degrees": float(valid_angles.mean()),
        "median_direction_change_degrees": float(np.median(valid_angles)),
        "max_direction_change_degrees": float(valid_angles.max()),
        "joins_over_30_degrees": int(np.sum(valid_angles > 30)),
        "joins_over_45_degrees": int(np.sum(valid_angles > 45)),
        "per_join": join_angles,
    },
    "local_polyline_turning": {
        "mean_degrees": float(local_angles.mean()) if len(local_angles) else None,
        "p95_degrees": float(np.percentile(local_angles, 95)) if len(local_angles) else None,
        "max_degrees": float(local_angles.max()) if len(local_angles) else None,
    },
    "limitations": [
        "Surface-distance check uses a finite triangle-centroid shortlist.",
        "Polyline intersection screening is not a volumetric mesh collision test.",
        "Visual placement does not establish anatomical ground truth.",
        "No mesh deformation, cutting, welding, or skeleton modification was performed.",
    ],
}

report_path = OUT / "geometric_validation_report.json"
report_path.write_text(json.dumps(report, indent=2))

print("\nCONTOUR GEOMETRIC VALIDATION")
print(json.dumps({
    "closed_loop_gap_mm": report["contour"]["closed_loop_endpoint_gap_mm"],
    "length_mm": report["contour"]["length_from_segment_records_mm"],
    "max_target_endpoint_error_mm": report["target_endpoint_validation"]["max_endpoint_error_mm"],
    "surface_distance_mean_mm": report["surface_adherence"]["distance_mean_mm"],
    "surface_distance_p95_mm": report["surface_adherence"]["distance_p95_mm"],
    "surface_distance_max_mm": report["surface_adherence"]["distance_max_mm"],
    "surface_samples_over_0_1mm": report["surface_adherence"]["samples_over_0_1mm"],
    "surface_samples_over_1mm": report["surface_adherence"]["samples_over_1mm"],
    "minimum_non_adjacent_clearance_mm": min_clearance,
    "pairs_below_2mm": len(close_pairs),
    "intersection_candidates_below_0_25mm": len(intersection_pairs),
    "join_angle_median_degrees": float(np.median(valid_angles)),
    "join_angle_max_degrees": float(valid_angles.max()),
    "joins_over_30_degrees": int(np.sum(valid_angles > 30)),
    "joins_over_45_degrees": int(np.sum(valid_angles > 45)),
}, indent=2))

print("\nREPORT:", report_path)

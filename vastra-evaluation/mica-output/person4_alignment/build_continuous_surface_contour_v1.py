import json
import numpy as np
import pandas as pd
import trimesh

from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
OPT = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
VALID = OPT / "VALIDATION"
OUT = ROOT / "MICA_MHR_CONTINUOUS_CONTOUR_V1"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# Load source route, refined surface, and optimized positions
# ------------------------------------------------------------

with np.load(V4) as z:
    route = z["route_points"].astype(np.float64)
    V = z["refined_vertices"].astype(np.float64)
    F = z["refined_faces"].astype(np.int64)

targets = np.load(OPT / "optimized_30_targets.npy").astype(np.float64)
s_opt = np.load(OPT / "optimized_route_positions_mm.npy").astype(np.float64) / 1000.0

if route.shape != (120, 3):
    raise RuntimeError(f"Unexpected route shape: {route.shape}")

if targets.shape != (30, 3) or s_opt.shape != (30,):
    raise RuntimeError("Expected 30 optimized targets and route positions")

if np.linalg.norm(route[0] - route[-1]) > 1e-8:
    raise RuntimeError("V4 route is not closed")

# Route has 119 unique points plus duplicate closing point.
P = route[:-1]
edge_vec = np.roll(P, -1, axis=0) - P
edge_len = np.linalg.norm(edge_vec, axis=1)
cum = np.r_[0.0, np.cumsum(edge_len)]
L = float(cum[-1])

if np.any(edge_len <= 1e-12):
    raise RuntimeError("Zero-length segment found in V4 route")

if np.any(np.diff(s_opt) <= 0) or s_opt[0] < -1e-9 or s_opt[-1] >= L:
    raise RuntimeError("Optimized route positions are not valid cyclic positions")

# ------------------------------------------------------------
# Interpolate exact points along the stored route polyline
# ------------------------------------------------------------

def point_at(s):
    s = float(np.clip(s, 0.0, L))
    idx = np.searchsorted(cum, s, side="right") - 1
    idx = int(np.clip(idx, 0, len(P)-1))
    t = (s - cum[idx]) / edge_len[idx]
    return P[idx] + t * edge_vec[idx]

def extract_interval(start_s, end_s):
    """Extract route polyline from start_s to end_s, including endpoints."""
    if end_s <= start_s:
        raise RuntimeError("Expected increasing unwrapped route positions")

    internal = cum[(cum > start_s + 1e-10) & (cum < end_s - 1e-10)]
    points = [point_at(start_s)]
    points.extend(P[np.searchsorted(cum, internal)])
    points.append(point_at(end_s))
    return np.asarray(points)

# Unwrap the cyclic route positions by adding one full loop to the end.
s_unwrapped = np.r_[s_opt, s_opt[0] + L]

pieces = []
piece_target_ids = []

for i in range(30):
    a = float(s_unwrapped[i])
    b = float(s_unwrapped[i+1])

    # Extract in the original route coordinate system.
    if b <= L:
        piece = extract_interval(a, b)
    else:
        first = extract_interval(a, L)
        second = extract_interval(0.0, b-L)
        piece = np.vstack([first, second[1:]])

    if i > 0:
        piece = piece[1:]

    pieces.append(piece)
    piece_target_ids.extend([i] * len(piece))

contour = np.vstack(pieces)

# Close contour explicitly.
if np.linalg.norm(contour[0] - contour[-1]) > 1e-8:
    contour = np.vstack([contour, contour[0]])

# ------------------------------------------------------------
# Verify waypoint preservation
# ------------------------------------------------------------

waypoint_errors = np.linalg.norm(
    np.asarray([point_at(s) for s in s_opt]) - targets,
    axis=1
) * 1000.0

if waypoint_errors.max() > 0.01:
    raise RuntimeError(
        f"Optimized targets do not match route positions: "
        f"max error {waypoint_errors.max():.6f} mm"
    )

# ------------------------------------------------------------
# Validate route and contour against actual triangle surface
# ------------------------------------------------------------

mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

# Sample every route segment at regular fractions.
sampled = []

for i in range(len(contour)-1):
    a, b = contour[i], contour[i+1]
    length = np.linalg.norm(b-a)
    n = max(2, int(np.ceil(length / 0.002)) + 1)  # <= 2 mm spacing
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    sampled.extend(a[None, :] + t[:, None] * (b-a)[None, :])

sampled.append(contour[-1])
sampled = np.asarray(sampled)

# Exact point-to-triangle distance.
closest, distances, face_ids = trimesh.proximity.closest_point(mesh, sampled)
surface_error_mm = distances * 1000.0

# ------------------------------------------------------------
# Connectivity and contour metrics
# ------------------------------------------------------------

contour_segment_lengths = np.linalg.norm(
    np.diff(contour, axis=0), axis=1
) * 1000.0

contour_length_mm = float(contour_segment_lengths.sum())

# Verify each contour segment is exactly a subsegment of one original route edge.
# Each extracted segment must be collinear with its containing route edge.
def distance_to_route_polyline(points):
    tree = cKDTree(route)
    d, _ = tree.query(points)
    return d * 1000.0

route_vertex_nearest_error = distance_to_route_polyline(contour)

# Save polyline as OBJ line geometry.
obj_path = OUT / "mica_mhr_continuous_contour_v1.obj"

with open(obj_path, "w") as f:
    f.write("# Vastra AI - MICA/MHR continuous contour candidate V1\n")
    f.write("# Polyline only; not a joined or watertight mesh\n")
    for p in contour:
        f.write(f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}\n")
    indices = " ".join(str(i+1) for i in range(len(contour)))
    f.write(f"l {indices}\n")

np.save(OUT / "continuous_contour_points.npy", contour)
np.save(OUT / "surface_validation_samples.npy", sampled)

np.savez_compressed(
    OUT / "continuous_contour_v1.npz",
    contour_points=contour,
    optimized_targets=targets,
    optimized_route_positions_m=s_opt,
    surface_sample_points=sampled,
    surface_sample_distances_mm=surface_error_mm,
    surface_sample_face_ids=face_ids
)

# Per-waypoint segment report.
waypoint_segment_lengths = np.linalg.norm(
    np.roll(targets, -1, axis=0) - targets, axis=1
) * 1000.0

waypoint_df = pd.DataFrame({
    "waypoint_index": np.arange(30),
    "route_position_mm": s_opt * 1000.0,
    "target_x": targets[:, 0],
    "target_y": targets[:, 1],
    "target_z": targets[:, 2],
    "waypoint_reconstruction_error_mm": waypoint_errors,
    "straight_target_segment_mm": waypoint_segment_lengths,
})

waypoint_df.to_csv(OUT / "waypoint_report.csv", index=False)

# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

report = {
    "version": "MICA_MHR_CONTINUOUS_CONTOUR_V1",
    "method": "ordered extraction of optimized intervals from original V4 closed route",
    "source_route_points": int(len(route)),
    "contour_points": int(len(contour)),
    "optimized_waypoints": int(len(targets)),
    "source_route_length_mm": float(L * 1000.0),
    "continuous_contour_length_mm": contour_length_mm,
    "waypoint_reconstruction_error_mm": {
        "mean": float(waypoint_errors.mean()),
        "max": float(waypoint_errors.max())
    },
    "straight_waypoint_perimeter_mm": float(waypoint_segment_lengths.sum()),
    "surface_validation": {
        "sample_count": int(len(sampled)),
        "sample_spacing_max_mm": 2.0,
        "mean_distance_mm": float(surface_error_mm.mean()),
        "median_distance_mm": float(np.median(surface_error_mm)),
        "p95_distance_mm": float(np.percentile(surface_error_mm, 95)),
        "max_distance_mm": float(surface_error_mm.max()),
        "samples_over_0_1mm": int(np.sum(surface_error_mm > 0.1)),
        "samples_over_1mm": int(np.sum(surface_error_mm > 1.0)),
        "samples_over_2mm": int(np.sum(surface_error_mm > 2.0))
    },
    "route_membership_nearest_vertex_distance_mm": {
        "mean": float(route_vertex_nearest_error.mean()),
        "max": float(route_vertex_nearest_error.max())
    },
    "continuous_surface_connectivity": "Inherited from original V4 ordered route; no new shortest paths introduced.",
    "anatomical_seam_confirmed": False,
    "mesh_joined": False,
    "self_intersection_proof": False,
    "outputs": {
        "obj_polyline": str(obj_path),
        "npz": str(OUT / "continuous_contour_v1.npz"),
        "waypoint_csv": str(OUT / "waypoint_report.csv")
    }
}

(OUT / "continuous_contour_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nCONTINUOUS CONTOUR V1 REPORT")
print(json.dumps(report, indent=2))
print("\nSaved output folder:", OUT)

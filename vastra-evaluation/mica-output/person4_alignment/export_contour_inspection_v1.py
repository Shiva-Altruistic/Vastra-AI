import csv
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4_DIR = ROOT / "CONSTRAINED_SURFACE_PATHS_V4"
OPT_DIR = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
CAND_DIR = ROOT / "MICA_MHR_SHORTER_ROUTES_V1"
OUT = CAND_DIR / "INSPECTION"
OUT.mkdir(parents=True, exist_ok=True)

# Load original refined MHR surface and route data.
data = np.load(V4_DIR / "surface_paths_v4.npz")
vertices = np.asarray(data["refined_vertices"], dtype=np.float64)
faces = np.asarray(data["refined_faces"], dtype=np.int64)
v4_route = np.asarray(data["route_points"], dtype=np.float64)

targets = np.asarray(
    np.load(OPT_DIR / "optimized_30_targets.npy"),
    dtype=np.float64,
)
candidate = np.asarray(
    np.load(CAND_DIR / "shorter_route_candidate_points.npy"),
    dtype=np.float64,
)

# Load per-segment audit.
with open(CAND_DIR / "segment_route_comparison.csv", newline="") as f:
    segment_rows = list(csv.DictReader(f))

if len(segment_rows) != 30:
    raise ValueError(f"Expected 30 segment rows, got {len(segment_rows)}")
if targets.shape != (30, 3):
    raise ValueError(f"Unexpected targets shape: {targets.shape}")
if candidate.ndim != 2 or candidate.shape[1] != 3:
    raise ValueError(f"Unexpected candidate shape: {candidate.shape}")

# Verify candidate is closed and finite.
if not np.isfinite(candidate).all():
    raise ValueError("Candidate contains NaN or infinite coordinates.")

closure_gap_mm = float(np.linalg.norm(candidate[0] - candidate[-1]) * 1000)
if closure_gap_mm > 0.01:
    raise ValueError(f"Candidate is not closed: {closure_gap_mm:.6f} mm")

# Each of the 30 target markers should be present in the candidate.
target_to_candidate_mm = np.linalg.norm(
    targets[:, None, :] - candidate[None, :, :], axis=2
).min(axis=1) * 1000

# Compute exact route lengths from the 30 individual segment records.
old_total_mm = sum(float(r["original_v4_arc_mm"]) for r in segment_rows)
new_total_mm = sum(float(r["new_surface_arc_mm"]) for r in segment_rows)
chord_total_mm = sum(float(r["target_chord_mm"]) for r in segment_rows)

# Create body surface. Use neutral grey so contours remain visible.
body = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)
body.visual.face_colors = np.tile(
    np.array([165, 170, 178, 255], dtype=np.uint8),
    (len(faces), 1),
)

scene = trimesh.Scene()
scene.add_geometry(body, geom_name="Person4_refined_MHR_surface")

def add_line(name, points, color, radius_hint=None):
    points = np.asarray(points, dtype=np.float64)
    segments = np.stack([points[:-1], points[1:]], axis=1)
    path = trimesh.load_path(segments)
    path.colors = np.tile(
        np.asarray(color, dtype=np.uint8),
        (len(path.entities), 1),
    )
    scene.add_geometry(path, geom_name=name)

# Original V4 path is explicitly closed.
v4_closed = np.vstack([v4_route, v4_route[0]])
add_line(
    "Original_V4_contour",
    v4_closed,
    [30, 100, 255, 255],
)

# Candidate path is already closed.
add_line(
    "Optimized_corridor_contour_V1",
    candidate,
    [255, 55, 45, 255],
)

# Add 30 target markers. Spheres are small and individually named.
for i, point in enumerate(targets):
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.004)
    marker.apply_translation(point)
    marker.visual.vertex_colors = np.tile(
        np.array([255, 210, 20, 255], dtype=np.uint8),
        (len(marker.vertices), 1),
    )
    scene.add_geometry(marker, geom_name=f"Target_{i:02d}")

# Export inspection GLB.
glb_path = OUT / "person4_contour_comparison_v1.glb"
scene.export(glb_path)

# Export a separate line-only OBJ for convenient inspection.
line_path = OUT / "contour_lines_v1.obj"
line_scene = trimesh.Scene()
line_scene.add_geometry(
    trimesh.load_path(np.stack([v4_closed[:-1], v4_closed[1:]], axis=1)),
    geom_name="Original_V4_blue",
)
line_scene.add_geometry(
    trimesh.load_path(np.stack([candidate[:-1], candidate[1:]], axis=1)),
    geom_name="Optimized_candidate_red",
)
line_scene.export(line_path)

# Write inspection summary.
report = {
    "asset": str(glb_path),
    "body_vertices": int(len(vertices)),
    "body_faces": int(len(faces)),
    "v4_route_points": int(len(v4_route)),
    "candidate_points": int(len(candidate)),
    "target_count": int(len(targets)),
    "closure_gap_mm": closure_gap_mm,
    "target_to_candidate_nearest_point_mm": {
        "mean": float(target_to_candidate_mm.mean()),
        "max": float(target_to_candidate_mm.max()),
    },
    "original_v4_length_mm": old_total_mm,
    "optimized_candidate_length_mm": new_total_mm,
    "target_chord_total_mm": chord_total_mm,
    "length_reduction_mm": old_total_mm - new_total_mm,
    "length_reduction_percent": (
        100 * (old_total_mm - new_total_mm) / old_total_mm
    ),
    "candidate_to_mica_perimeter_ratio": new_total_mm / 678.0687824387876,
    "visual_legend": {
        "grey": "Person 4 refined MHR surface",
        "blue": "Original V4 contour",
        "red": "Optimized corridor contour V1",
        "yellow": "30 optimized target markers",
    },
    "limitations": [
        "This is a geometric inspection asset, not a validated anatomical seam.",
        "The candidate has not yet passed a full surface-distance audit.",
        "No full 3D self-intersection test has been performed.",
        "No mesh deformation, cutting, welding, or skeleton modification was performed.",
    ],
}

(OUT / "inspection_report.json").write_text(json.dumps(report, indent=2))

print("\nINSPECTION EXPORT")
print(json.dumps(report, indent=2))
print("\nFiles:")
print(glb_path)
print(line_path)
print(OUT / "inspection_report.json")

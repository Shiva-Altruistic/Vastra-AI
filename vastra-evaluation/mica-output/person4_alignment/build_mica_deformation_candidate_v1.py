from pathlib import Path
import json

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
OUT = ALIGN / "MICA_LOWER_HEAD_DEFORMATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

MICA_PATH = ALIGN / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = ALIGN / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
V4_PATH = ALIGN / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
MHR_PATH = ROOT / "vastra.npz"

for p in (MICA_PATH, BOUNDARY_PATH, V4_PATH, MHR_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Missing required input: {p}")

# ------------------------------------------------------------
# Load immutable source geometry and correspondence.
# ------------------------------------------------------------
mica = trimesh.load(MICA_PATH, force="mesh", process=False)
V = np.asarray(mica.vertices, dtype=np.float64).copy()
F = np.asarray(mica.faces, dtype=np.int64).copy()

boundary_ids = np.load(BOUNDARY_PATH).astype(np.int64)
v4 = np.load(V4_PATH)
targets = np.asarray(v4["anchors"], dtype=np.float64)

if len(boundary_ids) != 30 or targets.shape != (30, 3):
    raise ValueError(
        f"Expected 30 boundary IDs and (30,3) targets; "
        f"got {len(boundary_ids)} and {targets.shape}"
    )
if boundary_ids.min() < 0 or boundary_ids.max() >= len(V):
    raise ValueError("Boundary vertex index is outside the MICA mesh.")

boundary_original = V[boundary_ids]
boundary_delta = targets - boundary_original
boundary_distance = np.linalg.norm(boundary_delta, axis=1)

# ------------------------------------------------------------
# Build weighted MICA mesh graph and geodesic distances
# from every boundary vertex.
# ------------------------------------------------------------
edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]],
])
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

edge_lengths = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
data = np.concatenate([edge_lengths, edge_lengths])

graph = coo_matrix(
    (data, (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

print("Computing MICA geodesic distances from 30 boundary vertices...")
distances = dijkstra(
    graph,
    directed=False,
    indices=boundary_ids,
    return_predecessors=False
)

if distances.ndim == 1:
    distances = distances[None, :]

# Distances are in meters because the source mesh is in meters.
min_distance = np.min(distances, axis=0)

# ------------------------------------------------------------
# Smooth displacement field:
# - Gaussian interpolation from the 30 boundary displacement vectors.
# - Smooth radial falloff to zero at the protected outer region.
# - Exact boundary constraints are imposed after interpolation.
# ------------------------------------------------------------
SIGMA_M = 0.035
FADE_RADIUS_M = 0.120

weights = np.exp(-0.5 * (distances / SIGMA_M) ** 2)
weight_sum = weights.sum(axis=0)

interpolated = (
    boundary_delta.T @ weights
) / np.maximum(weight_sum[None, :], 1e-12)
interpolated = interpolated.T

t = np.clip(min_distance / FADE_RADIUS_M, 0.0, 1.0)
smoothstep = t * t * (3.0 - 2.0 * t)
falloff = 1.0 - smoothstep

displacement = interpolated * falloff[:, None]

# Enforce exact target positions at the 30 boundary vertices.
displacement[boundary_ids] = boundary_delta

candidate_vertices = V + displacement

# ------------------------------------------------------------
# Geometry quality checks.
# ------------------------------------------------------------
original_mesh = trimesh.Trimesh(
    vertices=V.copy(), faces=F.copy(), process=False
)
candidate_mesh = trimesh.Trimesh(
    vertices=candidate_vertices.copy(), faces=F.copy(), process=False
)

original_areas = np.asarray(original_mesh.area_faces)
candidate_areas = np.asarray(candidate_mesh.area_faces)
area_ratio = candidate_areas / np.maximum(original_areas, 1e-15)

original_normals = np.asarray(original_mesh.face_normals)
candidate_normals = np.asarray(candidate_mesh.face_normals)
normal_dot = np.einsum(
    "ij,ij->i", original_normals, candidate_normals
)

degenerate_faces = np.where(candidate_areas < 1e-12)[0]
flipped_faces = np.where(normal_dot < 0.0)[0]
severe_area_change = np.where(
    (area_ratio < 0.25) | (area_ratio > 4.0)
)[0]

vertex_motion_mm = np.linalg.norm(displacement, axis=1) * 1000.0
boundary_residual_mm = (
    np.linalg.norm(candidate_vertices[boundary_ids] - targets, axis=1)
    * 1000.0
)

# Confirm the outer region has zero displacement.
protected = min_distance >= FADE_RADIUS_M
protected_max_motion_mm = (
    float(vertex_motion_mm[protected].max())
    if np.any(protected) else None
)

# Compare the upper/far-field geometry with the original.
unchanged_vertices = int(np.sum(vertex_motion_mm < 1e-8))

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "min": float(x.min()),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }

# ------------------------------------------------------------
# Export separate candidate OBJ and inspection GLB.
# ------------------------------------------------------------
candidate_obj = OUT / "mica_lower_head_deformed_candidate.obj"
candidate_mesh.export(candidate_obj)

# Load original Person 4 body for combined inspection scene.
mhr = np.load(MHR_PATH)
body_vertices = np.asarray(mhr["original_vertices"], dtype=np.float64)
body_faces = np.asarray(mhr["faces"], dtype=np.int64)

body_mesh = trimesh.Trimesh(
    vertices=body_vertices.copy(),
    faces=body_faces.copy(),
    process=False
)
body_mesh.visual.face_colors = [165, 178, 195, 255]

original_head_vis = trimesh.Trimesh(
    vertices=V.copy(), faces=F.copy(), process=False
)
original_head_vis.visual.face_colors = [115, 145, 185, 75]

candidate_head_vis = trimesh.Trimesh(
    vertices=candidate_vertices.copy(), faces=F.copy(), process=False
)
candidate_head_vis.visual.face_colors = [225, 165, 130, 255]

scene = trimesh.Scene()
scene.add_geometry(body_mesh, node_name="Person4_MHR_original_unchanged")
scene.add_geometry(original_head_vis, node_name="MICA_original_translucent")
scene.add_geometry(candidate_head_vis, node_name="MICA_deformed_candidate")

# Boundary target markers: green target, orange original.
for i, (a, b) in enumerate(zip(boundary_original, targets)):
    old_marker = trimesh.creation.icosphere(
        subdivisions=1, radius=0.0025
    )
    old_marker.apply_translation(a)
    old_marker.visual.vertex_colors = [255, 125, 35, 255]
    scene.add_geometry(old_marker, node_name=f"Original_boundary_{i:02d}")

    target_marker = trimesh.creation.icosphere(
        subdivisions=1, radius=0.0025
    )
    target_marker.apply_translation(b)
    target_marker.visual.vertex_colors = [70, 235, 100, 255]
    scene.add_geometry(target_marker, node_name=f"Target_boundary_{i:02d}")

glb_path = OUT / "mica_lower_head_deformation_inspection.glb"
scene.export(glb_path)

report = {
    "status": (
        "CANDIDATE_CREATED_GEOMETRY_CHECKS_PASSED"
        if len(degenerate_faces) == 0 and len(flipped_faces) == 0
        else "CANDIDATE_CREATED_GEOMETRY_WARNINGS"
    ),
    "method": (
        "Geodesic Gaussian interpolation of 30 boundary displacement "
        "vectors with smooth radial falloff and exact boundary constraints."
    ),
    "parameters": {
        "gaussian_sigma_mm": SIGMA_M * 1000,
        "fade_radius_mm": FADE_RADIUS_M * 1000,
        "boundary_constraint_count": int(len(boundary_ids)),
    },
    "source": {
        "mica_obj": str(MICA_PATH),
        "mhr_npz": str(MHR_PATH),
        "v4_correspondence": str(V4_PATH),
    },
    "counts": {
        "mica_vertices": int(len(V)),
        "mica_faces": int(len(F)),
        "mhr_vertices": int(len(body_vertices)),
        "mhr_faces": int(len(body_faces)),
        "boundary_vertices": int(len(boundary_ids)),
    },
    "boundary_displacement_mm": stats(boundary_distance * 1000),
    "boundary_fit_residual_mm": stats(boundary_residual_mm),
    "all_vertex_displacement_mm": stats(vertex_motion_mm),
    "protected_region": {
        "vertices_at_or_beyond_fade_radius": int(protected.sum()),
        "maximum_displacement_mm": protected_max_motion_mm,
        "vertices_with_negligible_motion": unchanged_vertices,
    },
    "mesh_quality": {
        "degenerate_face_count": int(len(degenerate_faces)),
        "flipped_face_count": int(len(flipped_faces)),
        "severe_area_change_face_count": int(len(severe_area_change)),
        "area_ratio_min": float(area_ratio.min()),
        "area_ratio_p05": float(np.percentile(area_ratio, 5)),
        "area_ratio_median": float(np.median(area_ratio)),
        "area_ratio_p95": float(np.percentile(area_ratio, 95)),
        "area_ratio_max": float(area_ratio.max()),
        "minimum_face_normal_dot": float(normal_dot.min()),
    },
    "limitations": [
        "This is a deformation candidate, not a welded head-body mesh.",
        "The boundary targets are the existing V4 projected correspondences.",
        "The fade radius is a controlled test parameter, not an anatomical guarantee.",
        "Self-intersection testing is not performed by this script.",
        "Facial landmark preservation must be visually and numerically validated.",
        "The original MICA OBJ, MHR NPZ, and skeleton were not modified.",
    ],
    "outputs": {
        "candidate_obj": str(candidate_obj),
        "inspection_glb": str(glb_path),
        "report": str(OUT / "deformation_candidate_report.json"),
    },
}

(OUT / "deformation_candidate_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nCreated candidate folder:", OUT)

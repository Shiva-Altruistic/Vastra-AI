import json
import numpy as np
import trimesh

from pathlib import Path
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra


# ------------------------------------------------------------
# Paths and configuration
# ------------------------------------------------------------

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

MESH_PATH = ROOT / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
LANDMARK_PATH = ROOT / "mica_landmarks_person4_fresh_aligned.npy"
V4_PATH = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

OUT = ROOT / "MICA_LAPLACIAN_DEFORMATION_V2"
OUT.mkdir(parents=True, exist_ok=True)

RADIUS_MM = 120.0
REGULARIZATION = 1e-8
CONFLICT_TOL_MM = 0.1


# ------------------------------------------------------------
# Load and validate source data
# ------------------------------------------------------------

mesh = trimesh.load(MESH_PATH, force="mesh", process=False)

V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

boundary = np.load(BOUNDARY_PATH).astype(np.int64)
landmarks = np.load(LANDMARK_PATH)

if landmarks.ndim == 3:
    landmarks = landmarks[0]

if V.shape != (5023, 3) or F.shape != (9976, 3):
    raise RuntimeError(f"Unexpected MICA topology: {V.shape}, {F.shape}")

if len(boundary) != 30:
    raise RuntimeError(f"Expected 30 boundary vertices, got {len(boundary)}")

if landmarks.shape != (68, 3):
    raise RuntimeError(f"Unexpected landmark shape: {landmarks.shape}")

if np.any(boundary < 0) or np.any(boundary >= len(V)):
    raise RuntimeError("Boundary indices are outside the MICA mesh")

v4 = np.load(V4_PATH)

if "anchors" not in v4:
    raise RuntimeError(f"V4 NPZ has no 'anchors' field. Available: {list(v4.keys())}")

targets = np.asarray(v4["anchors"], dtype=np.float64)

if targets.shape != (30, 3) or not np.isfinite(targets).all():
    raise RuntimeError(f"Invalid V4 anchors: {targets.shape}")

# Boundary order must correspond to V4 anchor order.
boundary_displacements = targets - V[boundary]

print("Loaded MICA:", V.shape, F.shape)
print("Loaded boundary targets:", targets.shape)


# ------------------------------------------------------------
# Build mesh-edge graph and geodesic distances
# ------------------------------------------------------------

face_edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]],
])

edges = np.unique(np.sort(face_edges, axis=1), axis=0)

edge_lengths = np.linalg.norm(
    V[edges[:, 0]] - V[edges[:, 1]], axis=1
)

if np.any(edge_lengths <= 0):
    raise RuntimeError("Zero-length mesh edge detected")

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
weights = np.concatenate([edge_lengths, edge_lengths])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

distances = dijkstra(
    graph,
    directed=False,
    indices=boundary
)

if distances.ndim == 1:
    distances = distances[None, :]

geo = distances.min(axis=0)

radius = RADIUS_MM / 1000.0

reachable = np.isfinite(geo)
inside = reachable & (geo < radius)

# Landmark coordinates are mapped to their nearest source vertices.
from scipy.spatial import cKDTree

_, landmark_ids = cKDTree(V).query(landmarks)
landmark_ids = np.unique(landmark_ids).astype(np.int64)

boundary_ids = np.unique(boundary)

# Detect conflicting constraints before solving.
overlap = np.intersect1d(boundary_ids, landmark_ids)

if len(overlap):
    boundary_overlap_mask = np.isin(boundary, overlap)
    overlap_displacements = np.linalg.norm(
        boundary_displacements[boundary_overlap_mask], axis=1
    ) * 1000.0

    if np.any(overlap_displacements > CONFLICT_TOL_MM):
        raise RuntimeError(
            "Boundary targets conflict with fixed landmark vertices. "
            "No deformation was generated. "
            f"Conflicting vertices: {overlap.tolist()}; "
            f"displacements mm: {overlap_displacements.tolist()}"
        )

# Free vertices are reachable, inside the radius, and not pinned.
free_mask = inside.copy()
free_mask[boundary_ids] = False
free_mask[landmark_ids] = False

free_ids = np.flatnonzero(free_mask)

if len(free_ids) == 0:
    raise RuntimeError("No free vertices remain after constraint selection")

print("\nConstraint counts")
print("Reachable vertices:", int(reachable.sum()))
print("Unreachable vertices:", int((~reachable).sum()))
print("Inside 120 mm:", int(inside.sum()))
print("Boundary pins:", len(boundary_ids))
print("Landmark pins:", len(landmark_ids))
print("Free vertices:", len(free_ids))
print("Fixed vertices:", len(V) - len(free_ids))


# ------------------------------------------------------------
# Construct cotangent Laplacian
# ------------------------------------------------------------

a = V[F[:, 0]]
b = V[F[:, 1]]
c = V[F[:, 2]]

area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)

if np.any(area2 < 1e-12):
    raise RuntimeError("Degenerate source triangle found")

cot_a = np.einsum("ij,ij->i", b - a, c - a) / area2
cot_b = np.einsum("ij,ij->i", a - b, c - b) / area2
cot_c = np.einsum("ij,ij->i", a - c, b - c) / area2

# Each edge receives half the cotangent of its opposite angle.
edge_i = np.concatenate([F[:, 1], F[:, 0], F[:, 0]])
edge_j = np.concatenate([F[:, 2], F[:, 2], F[:, 1]])
edge_w = 0.5 * np.concatenate([cot_a, cot_b, cot_c])

# Accumulate duplicate edge contributions.
edge_key = np.sort(np.column_stack([edge_i, edge_j]), axis=1)
unique_edges, inverse = np.unique(edge_key, axis=0, return_inverse=True)

cot_weights = np.zeros(len(unique_edges), dtype=np.float64)
np.add.at(cot_weights, inverse, edge_w)

i = unique_edges[:, 0]
j = unique_edges[:, 1]

diag_values = np.zeros(len(V), dtype=np.float64)
np.add.at(diag_values, i, cot_weights)
np.add.at(diag_values, j, cot_weights)

L = coo_matrix(
    (
        np.concatenate([
            diag_values,
            -cot_weights,
            -cot_weights
        ]),
        (
            np.concatenate([
                np.arange(len(V)),
                i,
                j
            ]),
            np.concatenate([
                np.arange(len(V)),
                j,
                i
            ])
        )
    ),
    shape=(len(V), len(V))
).tocsr()

# Normalize the Laplacian to improve numerical conditioning.
scale = np.median(np.abs(L.diagonal()))

if not np.isfinite(scale) or scale <= 0:
    raise RuntimeError("Invalid cotangent Laplacian scale")

L = L / scale

# Biharmonic smoothness energy: minimize ||L * displacement||^2.
Q = (L.T @ L).tocsr()

median_q_diag = np.median(Q.diagonal()[Q.diagonal() > 0])

if not np.isfinite(median_q_diag) or median_q_diag <= 0:
    raise RuntimeError("Invalid biharmonic system")

Q = Q + diags(
    np.full(len(V), REGULARIZATION * median_q_diag)
)


# ------------------------------------------------------------
# Apply exact Dirichlet constraints
# ------------------------------------------------------------

fixed_mask = ~free_mask
fixed_ids = np.flatnonzero(fixed_mask)

fixed_displacement = np.zeros((len(V), 3), dtype=np.float64)

# Exact target displacement at the 30 boundary vertices.
fixed_displacement[boundary] = boundary_displacements

# Landmark pins and all other fixed vertices remain unchanged.
# The overlap check above prevents conflicting boundary constraints.

Q_ff = Q[free_ids][:, free_ids].tocsc()
Q_fc = Q[free_ids][:, fixed_ids].tocsr()

rhs = -(Q_fc @ fixed_displacement[fixed_ids])

solution = np.zeros((len(V), 3), dtype=np.float64)
solution[fixed_ids] = fixed_displacement[fixed_ids]

for axis in range(3):
    solution[free_ids, axis] = spsolve(Q_ff, rhs[:, axis])

if not np.isfinite(solution).all():
    raise RuntimeError("Solver produced non-finite displacement values")

# Relative linear-system residual.
solver_residuals = []

for axis in range(3):
    r = Q_ff @ solution[free_ids, axis] - rhs[:, axis]
    denom = max(np.linalg.norm(rhs[:, axis]), 1e-15)
    solver_residuals.append(float(np.linalg.norm(r) / denom))


# ------------------------------------------------------------
# Create candidate and evaluate geometry
# ------------------------------------------------------------

V2 = V + solution

boundary_error_mm = (
    np.linalg.norm(V2[boundary] - targets, axis=1) * 1000.0
)

landmark_motion_mm = (
    np.linalg.norm(solution[landmark_ids], axis=1) * 1000.0
)

displacement_mm = np.linalg.norm(solution, axis=1) * 1000.0

# Triangle area and normal comparisons.
old_tri = V[F]
new_tri = V2[F]

old_cross = np.cross(
    old_tri[:, 1] - old_tri[:, 0],
    old_tri[:, 2] - old_tri[:, 0]
)

new_cross = np.cross(
    new_tri[:, 1] - new_tri[:, 0],
    new_tri[:, 2] - new_tri[:, 0]
)

old_area = np.linalg.norm(old_cross, axis=1) * 0.5
new_area = np.linalg.norm(new_cross, axis=1) * 0.5

area_ratio = new_area / np.maximum(old_area, 1e-15)

normal_dot = np.einsum(
    "ij,ij->i",
    old_cross / np.maximum(np.linalg.norm(old_cross, axis=1)[:, None], 1e-15),
    new_cross / np.maximum(np.linalg.norm(new_cross, axis=1)[:, None], 1e-15)
)

# Edge displacement variation.
edge_delta = np.linalg.norm(
    solution[edges[:, 0]] - solution[edges[:, 1]], axis=1
) * 1000.0

# Save candidate mesh.
candidate = trimesh.Trimesh(
    vertices=V2,
    faces=F,
    process=False
)

obj_path = OUT / "mica_lower_head_laplacian_v2_candidate.obj"
glb_path = OUT / "mica_lower_head_laplacian_v2_inspection.glb"

candidate.export(obj_path)
candidate.export(glb_path)

np.save(OUT / "vertex_displacements_mm.npy", solution * 1000.0)


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

report = {
    "version": "MICA_LAPLACIAN_DEFORMATION_V2",
    "method": "cotangent biharmonic deformation with exact Dirichlet constraints",
    "radius_mm": RADIUS_MM,
    "source_vertices": int(len(V)),
    "source_faces": int(len(F)),
    "reachable_vertices": int(reachable.sum()),
    "unreachable_vertices": int((~reachable).sum()),
    "inside_radius_vertices": int(inside.sum()),
    "boundary_pin_count": int(len(boundary_ids)),
    "landmark_pin_count": int(len(landmark_ids)),
    "free_vertex_count": int(len(free_ids)),
    "fixed_vertex_count": int(len(fixed_ids)),
    "boundary_fit_error_mm": {
        "mean": float(boundary_error_mm.mean()),
        "max": float(boundary_error_mm.max())
    },
    "landmark_pin_motion_mm": {
        "max": float(landmark_motion_mm.max()),
        "mean": float(landmark_motion_mm.mean())
    },
    "displacement_mm": {
        "mean": float(displacement_mm.mean()),
        "median": float(np.median(displacement_mm)),
        "p95": float(np.percentile(displacement_mm, 95)),
        "max": float(displacement_mm.max()),
        "vertices_over_1mm": int(np.sum(displacement_mm > 1)),
        "vertices_over_5mm": int(np.sum(displacement_mm > 5)),
        "vertices_over_10mm": int(np.sum(displacement_mm > 10))
    },
    "edge_displacement_difference_mm": {
        "mean": float(edge_delta.mean()),
        "p95": float(np.percentile(edge_delta, 95)),
        "max": float(edge_delta.max())
    },
    "triangle_area_ratio": {
        "min": float(area_ratio.min()),
        "mean": float(area_ratio.mean()),
        "p95": float(np.percentile(area_ratio, 95)),
        "max": float(area_ratio.max()),
        "faces_increased_over_25_percent": int(np.sum(area_ratio > 1.25)),
        "faces_decreased_over_25_percent": int(np.sum(area_ratio < 0.75))
    },
    "face_normal_dot": {
        "mean": float(normal_dot.mean()),
        "min": float(normal_dot.min()),
        "faces_below_0_9": int(np.sum(normal_dot < 0.9)),
        "faces_below_0_8": int(np.sum(normal_dot < 0.8)),
        "flipped_faces": int(np.sum(normal_dot < 0))
    },
    "solver_relative_residuals": solver_residuals,
    "self_intersection_tested": False,
    "anatomical_seam_confirmed": False,
    "outputs": {
        "obj": str(obj_path),
        "glb": str(glb_path)
    }
}

report_path = OUT / "deformation_v2_report.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

print("\n========== V2 RESULTS ==========")
print(json.dumps(report, indent=2))
print("\nSaved OBJ:", obj_path)
print("Saved GLB:", glb_path)
print("Saved report:", report_path)

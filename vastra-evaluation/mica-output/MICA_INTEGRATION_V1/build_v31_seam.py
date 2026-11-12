import json
import numpy as np
import trimesh
import igl

from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
MICA_PATH = OUT / "mica_head_person4_aligned.obj"
SEAM_PATH = OUT / "ordered_seam_correspondence.npz"

# Load original aligned MICA mesh and existing correspondence.
mesh = trimesh.load(MICA_PATH, force="mesh", process=False)
V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

seam = np.load(SEAM_PATH)
projected = seam["mica_projected_points"].astype(np.float64)
triangle_ids = seam["mica_triangle_ids"].astype(np.int64)

if len(projected) != 178 or len(triangle_ids) != 178:
    raise RuntimeError("Expected the existing 178-point seam correspondence.")

if triangle_ids.min() < 0 or triangle_ids.max() >= len(F):
    raise RuntimeError("Seam contains invalid MICA triangle IDs.")

# Find one MICA vertex anchor for each projected seam point.
anchors = []
anchor_errors = []

for point, face_id in zip(projected, triangle_ids):
    tri = F[face_id]
    candidates = V[tri]
    distances = np.linalg.norm(candidates - point, axis=1)
    best = int(np.argmin(distances))
    anchors.append(int(tri[best]))
    anchor_errors.append(float(distances[best]))

anchors = np.asarray(anchors, dtype=np.int64)
anchor_errors = np.asarray(anchor_errors)

if len(np.unique(anchors)) < 20:
    raise RuntimeError("Too few unique seam anchors; refusing to cut.")

# Build graph from actual MICA mesh edges.
edge_pairs = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])
edge_pairs = np.sort(edge_pairs, axis=1)
edge_pairs = np.unique(edge_pairs, axis=0)

edge_lengths = np.linalg.norm(
    V[edge_pairs[:, 0]] - V[edge_pairs[:, 1]], axis=1
)

# Encourage paths to follow the projected seam rather than shortcutting.
curve_tree = cKDTree(projected)
midpoints = (V[edge_pairs[:, 0]] + V[edge_pairs[:, 1]]) / 2
curve_distances, _ = curve_tree.query(midpoints, k=1)

# Distances are in the aligned MICA coordinate units.
# The attraction term discourages paths far from the projected curve.
scale = 0.015
costs = edge_lengths * (1.0 + (curve_distances / scale) ** 2)

n_vertices = len(V)
rows = np.concatenate([edge_pairs[:, 0], edge_pairs[:, 1]])
cols = np.concatenate([edge_pairs[:, 1], edge_pairs[:, 0]])
weights = np.concatenate([costs, costs])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(n_vertices, n_vertices)
).tocsr()

# Route between consecutive anchors, including the closing segment.
path = []

for i in range(len(anchors)):
    start = int(anchors[i])
    end = int(anchors[(i + 1) % len(anchors)])

    distances, predecessors = dijkstra(
        graph,
        directed=False,
        indices=start,
        return_predecessors=True
    )

    if not np.isfinite(distances[end]):
        raise RuntimeError(f"No mesh-edge route between seam anchors {i} and {(i+1)%len(anchors)}.")

    segment = [end]
    current = end

    while current != start:
        current = int(predecessors[current])
        if current < 0:
            raise RuntimeError("Shortest-path reconstruction failed.")
        segment.append(current)

    segment.reverse()

    if path:
        path.extend(segment[1:])
    else:
        path.extend(segment)

# Remove repeated closure vertex and consecutive duplicates.
clean_path = []
for vertex in path:
    if not clean_path or clean_path[-1] != vertex:
        clean_path.append(vertex)

if clean_path[-1] == clean_path[0]:
    clean_path.pop()

path = np.asarray(clean_path, dtype=np.int64)

if len(path) < 20 or len(np.unique(path)) != len(path):
    raise RuntimeError("Generated seam path is too short or self-repeating.")

# Convert path edges into libigl's per-face, per-edge cut flags.
path_edges = {
    tuple(sorted((int(path[i]), int(path[(i + 1) % len(path)]))))
    for i in range(len(path))
}

C = np.zeros((len(F), 3), dtype=bool)

# libigl cut_mesh uses the three face edges:
# (F[:,1], F[:,2]), (F[:,2], F[:,0]), (F[:,0], F[:,1]).
face_edge_slots = [
    (1, 2),
    (2, 0),
    (0, 1)
]

for face_index, tri in enumerate(F):
    for slot, (a, b) in enumerate(face_edge_slots):
        edge = tuple(sorted((int(tri[a]), int(tri[b]))))
        if edge in path_edges:
            C[face_index, slot] = True

matched_edges = int(C.sum())
if matched_edges != len(path_edges):
    raise RuntimeError(
        f"Cut-edge mapping mismatch: {matched_edges} flags for {len(path_edges)} path edges."
    )

# Execute actual topology cut.
Vn, Fn, I = igl.cut_mesh(
    np.ascontiguousarray(V),
    np.ascontiguousarray(F),
    np.ascontiguousarray(C)
)

Vn = np.asarray(Vn, dtype=np.float64)
Fn = np.asarray(Fn, dtype=np.int64)
I = np.asarray(I, dtype=np.int64)

if not np.isfinite(Vn).all():
    raise RuntimeError("Cut mesh contains non-finite vertices.")

if Fn.min() < 0 or Fn.max() >= len(Vn):
    raise RuntimeError("Cut mesh contains invalid face indices.")

# Save cut mesh and mapping; never overwrite original MICA or V3.
cut_mesh = trimesh.Trimesh(vertices=Vn, faces=Fn, process=False)
cut_mesh.export(OUT / "mica_head_v31_cut.obj")

np.savez_compressed(
    OUT / "mica_v31_cut_mapping.npz",
    original_vertex_index=I,
    seam_path_vertex_ids=path,
    seam_path_edges=np.asarray(sorted(path_edges), dtype=np.int64),
    cut_flags=C
)

try:
    loops = igl.boundary_loop_all(Fn)
    loop_lengths = [len(loop) for loop in loops]
except Exception:
    loops = []
    loop_lengths = []

report = {
    "stage": "V3.1 MICA seam path and topology cut",
    "original_mica_vertices": int(len(V)),
    "original_mica_faces": int(len(F)),
    "projected_seam_points": int(len(projected)),
    "unique_seam_anchors": int(len(np.unique(anchors))),
    "anchor_error_mean": float(anchor_errors.mean()),
    "anchor_error_max": float(anchor_errors.max()),
    "mesh_edge_path_vertices": int(len(path)),
    "mesh_edge_path_edges": int(len(path_edges)),
    "cut_edge_flags": matched_edges,
    "cut_vertices": int(len(Vn)),
    "cut_faces": int(len(Fn)),
    "boundary_loop_count": int(len(loops)),
    "boundary_loop_lengths": loop_lengths,
    "cut_mesh_watertight": bool(cut_mesh.is_watertight),
    "cut_mesh_winding_consistent": bool(cut_mesh.is_winding_consistent),
    "original_assets_modified": False,
    "status": "CUT_GENERATED_REQUIRES_SEAM_REVIEW"
}

(OUT / "v31_seam_cut_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nGenerated:")
print(OUT / "mica_head_v31_cut.obj")
print(OUT / "mica_v31_cut_mapping.npz")
print(OUT / "v31_seam_cut_report.json")

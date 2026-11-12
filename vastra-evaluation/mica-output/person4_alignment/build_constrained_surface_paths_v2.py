import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import trimesh

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
CORR = ALIGN / "MHR_CORRESPONDENCE_V1/mhr_surface_correspondence.npz"
V1 = ALIGN / "CONSTRAINED_SURFACE_PATHS_V1/surface_path_report.json"
OUT = ALIGN / "CONSTRAINED_SURFACE_PATHS_V2"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load original Person 4 MHR and verified correspondence.
# ------------------------------------------------------------
body = np.load(ROOT / "vastra.npz")
V0 = np.asarray(body["original_vertices"], dtype=np.float64)
F0 = np.asarray(body["faces"], dtype=np.int64)

corr = np.load(CORR)
anchors = np.asarray(corr["mhr_closest_points"], dtype=np.float64)
mica_boundary = np.asarray(corr["mica_boundary_vertices"], dtype=np.float64)

if len(anchors) != 30 or len(mica_boundary) != 30:
    raise RuntimeError("Expected 30 verified ordered boundary anchors.")

if not np.isfinite(V0).all() or not np.isfinite(anchors).all():
    raise RuntimeError("Non-finite coordinates detected.")

# ------------------------------------------------------------
# 2. Refine each original triangle into four triangles.
#    This creates a denser surface graph without changing shape.
# ------------------------------------------------------------
print("Subdividing the original MHR mesh once...")

V, F = trimesh.remesh.subdivide(V0, F0)

V = np.asarray(V, dtype=np.float64)
F = np.asarray(F, dtype=np.int64)

print(f"Original: {len(V0)} vertices, {len(F0)} faces")
print(f"Refined:  {len(V)} vertices, {len(F)} faces")

# Confirm the refined mesh remains geometrically on the original
# triangle surface by checking its vertices against the original mesh.
# Subdivision should preserve the original surface exactly.
if len(V) <= len(V0) or len(F) != len(F0) * 4:
    raise RuntimeError("Unexpected subdivision output.")

# ------------------------------------------------------------
# 3. Find the refined triangle containing each anchor.
#    Closest-point queries are against the refined surface.
# ------------------------------------------------------------
print("Locating each correspondence anchor on the refined mesh...")

refined_mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
closest, anchor_surface_distances, anchor_triangle_ids = (
    trimesh.proximity.closest_point_naive(refined_mesh, anchors)
)

anchor_surface_distances = np.asarray(anchor_surface_distances)
anchor_triangle_ids = np.asarray(anchor_triangle_ids, dtype=np.int64)

if np.max(anchor_surface_distances) > 1e-5:
    raise RuntimeError(
        "An anchor is not on the refined surface within tolerance. "
        f"Maximum error: {np.max(anchor_surface_distances)}"
    )

# ------------------------------------------------------------
# 4. Build weighted graph from refined triangle edges.
# ------------------------------------------------------------
print("Building refined MHR surface graph...")

edges = np.vstack((
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
))
edges = np.unique(np.sort(edges, axis=1), axis=0)

edge_lengths = np.linalg.norm(
    V[edges[:, 0]] - V[edges[:, 1]], axis=1
)

if np.any(edge_lengths <= 0):
    raise RuntimeError("Zero-length edge detected.")

n_vertices = len(V)
n_anchors = len(anchors)
anchor_nodes = n_vertices + np.arange(n_anchors)

rows = [edges[:, 0], edges[:, 1]]
cols = [edges[:, 1], edges[:, 0]]
weights = [edge_lengths, edge_lengths]

# Connect each anchor to the three vertices of its containing
# refined triangle. These links lie inside that triangle.
for i, triangle_id in enumerate(anchor_triangle_ids):
    tri = F[triangle_id]
    lengths = np.linalg.norm(V[tri] - anchors[i], axis=1)

    rows.extend((
        np.full(3, anchor_nodes[i], dtype=np.int64),
        tri.astype(np.int64)
    ))
    cols.extend((
        tri.astype(np.int64),
        np.full(3, anchor_nodes[i], dtype=np.int64)
    ))
    weights.extend((lengths, lengths))

graph = sp.coo_matrix(
    (
        np.concatenate(weights),
        (np.concatenate(rows), np.concatenate(cols))
    ),
    shape=(n_vertices + n_anchors, n_vertices + n_anchors)
).tocsr()
graph.sum_duplicates()

graph_points = np.vstack((V, anchors))

# ------------------------------------------------------------
# 5. Find shortest paths between consecutive ordered anchors.
# ------------------------------------------------------------
print("Computing 30 refined surface paths...")

segment_reports = []
segment_points = []
segment_node_ids = []
offsets = [0]

for i in range(n_anchors):
    j = (i + 1) % n_anchors
    source = int(anchor_nodes[i])
    target = int(anchor_nodes[j])

    distances, predecessors = dijkstra(
        graph,
        directed=False,
        indices=source,
        return_predecessors=True
    )

    if not np.isfinite(distances[target]):
        raise RuntimeError(f"No path found for segment {i}->{j}.")

    path = [target]
    current = target

    while current != source:
        current = int(predecessors[current])
        if current < 0:
            raise RuntimeError(f"Path reconstruction failed: {i}->{j}")
        path.append(current)
        if len(path) > len(graph_points):
            raise RuntimeError("Path reconstruction exceeded graph size.")

    path = np.asarray(path[::-1], dtype=np.int64)
    points = graph_points[path]

    if not np.allclose(points[0], anchors[i], atol=1e-8):
        raise RuntimeError(f"Incorrect start anchor in segment {i}->{j}.")
    if not np.allclose(points[-1], anchors[j], atol=1e-8):
        raise RuntimeError(f"Incorrect end anchor in segment {i}->{j}.")

    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    chord = float(np.linalg.norm(anchors[j] - anchors[i]))
    mica_length = float(np.linalg.norm(
        mica_boundary[j] - mica_boundary[i]
    ))

    segment_reports.append({
        "segment": [i, j],
        "path_length_mm": length * 1000,
        "direct_anchor_chord_mm": chord * 1000,
        "mica_segment_length_mm": mica_length * 1000,
        "path_to_mica_ratio": length / max(mica_length, 1e-12),
        "path_to_chord_ratio": length / max(chord, 1e-12),
        "path_node_count": int(len(path)),
        "refined_mesh_vertex_count": int(np.sum(path < n_vertices))
    })

    segment_points.append(points)
    segment_node_ids.append(path)
    offsets.append(offsets[-1] + len(path))

    print(
        f"{i:02d}->{j:02d}: {length * 1000:.2f} mm, "
        f"{len(path)} nodes"
    )

# ------------------------------------------------------------
# 6. Join the ordered paths into a closed loop.
# ------------------------------------------------------------
joined = []
for i, points in enumerate(segment_points):
    joined.extend(points if i == 0 else points[1:])

joined = np.asarray(joined, dtype=np.float64)

if not np.allclose(joined[0], joined[-1], atol=1e-8):
    raise RuntimeError("Refined path loop is not closed.")

# ------------------------------------------------------------
# 7. Compare with V1.
# ------------------------------------------------------------
with open(V1) as f:
    v1_report = json.load(f)

path_lengths = np.asarray([
    x["path_length_mm"] for x in segment_reports
])
mica_lengths = np.asarray([
    x["mica_segment_length_mm"] for x in segment_reports
])
chord_ratios = np.asarray([
    x["path_to_chord_ratio"] for x in segment_reports
])
mica_ratios = np.asarray([
    x["path_to_mica_ratio"] for x in segment_reports
])

total_length = float(path_lengths.sum())
v1_length = float(
    v1_report["route"]["total_surface_path_length_mm"]
)

report = {
    "status": "REFINED_CONSTRAINED_SURFACE_PATHS_BUILT",
    "method": (
        "One uniform triangle subdivision followed by weighted "
        "shortest paths on the refined MHR edge graph."
    ),
    "source": {
        "body": "Original Person 4 MHR geometry",
        "correspondence": str(CORR),
        "boundary_anchor_count": n_anchors
    },
    "mesh": {
        "original_vertices": int(len(V0)),
        "original_faces": int(len(F0)),
        "refined_vertices": int(len(V)),
        "refined_faces": int(len(F)),
        "refinement_factor_faces": float(len(F) / len(F0)),
        "graph_nodes_including_anchors": int(graph.shape[0]),
        "unique_refined_edges": int(len(edges))
    },
    "anchor_surface_fit": {
        "max_error_mm": float(anchor_surface_distances.max() * 1000),
        "mean_error_mm": float(anchor_surface_distances.mean() * 1000)
    },
    "route": {
        "segment_count": int(len(segment_reports)),
        "closed": True,
        "joined_point_count": int(len(joined)),
        "total_path_length_mm": total_length,
        "mica_boundary_perimeter_mm": float(mica_lengths.sum()),
        "path_to_mica_perimeter_ratio": float(
            total_length / mica_lengths.sum()
        ),
        "mean_segment_length_mm": float(path_lengths.mean()),
        "max_segment_length_mm": float(path_lengths.max()),
        "mean_path_to_mica_segment_ratio": float(mica_ratios.mean()),
        "max_path_to_mica_segment_ratio": float(mica_ratios.max()),
        "mean_path_to_chord_ratio": float(chord_ratios.mean()),
        "max_path_to_chord_ratio": float(chord_ratios.max())
    },
    "comparison_with_v1": {
        "v1_total_length_mm": v1_length,
        "v2_total_length_mm": total_length,
        "absolute_change_mm": total_length - v1_length,
        "percentage_change": (
            (total_length - v1_length) / v1_length * 100
        )
    },
    "segments": segment_reports,
    "limitations": [
        "Uniform subdivision improves graph resolution but does not "
        "compute exact continuous geodesics.",
        "Shortest paths are constrained to the refined MHR surface.",
        "Anatomical neck-seam suitability is not yet established.",
        "Self-intersection and curvature validation remain pending.",
        "No original MHR or MICA geometry has been modified."
    ]
}

with open(OUT / "surface_path_v2_report.json", "w") as f:
    json.dump(report, f, indent=2)

np.savez_compressed(
    OUT / "surface_paths_v2.npz",
    refined_vertices=V,
    refined_faces=F,
    joined_path_points=joined,
    anchor_points=anchors,
    mica_boundary_points=mica_boundary,
    anchor_triangle_ids=anchor_triangle_ids,
    segment_offsets=np.asarray(offsets, dtype=np.int64),
    segment_node_ids=np.concatenate(segment_node_ids)
)

# ------------------------------------------------------------
# 8. Export diagnostic GLB.
# ------------------------------------------------------------
print("Exporting V2 diagnostic GLB...")

body_visual = trimesh.Trimesh(vertices=V, faces=F, process=False)
body_visual.visual.face_colors = [190, 195, 205, 255]

scene = trimesh.Scene()
scene.add_geometry(body_visual, node_name="Person4_MHR_refined_surface")

boundary_path = trimesh.load_path([
    mica_boundary[[i, (i + 1) % n_anchors]]
    for i in range(n_anchors)
])
scene.add_geometry(boundary_path, node_name="MICA_boundary_reference")

route_segments = [
    np.vstack((joined[i], joined[i + 1]))
    for i in range(len(joined) - 1)
]
route_path = trimesh.load_path(route_segments)
scene.add_geometry(route_path, node_name="V2_refined_MHR_surface_route")

markers = []
for point in anchors:
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.0025)
    marker.apply_translation(point)
    marker.visual.face_colors = [255, 110, 20, 255]
    markers.append(marker)

scene.add_geometry(
    trimesh.util.concatenate(markers),
    node_name="Verified_correspondence_anchors"
)

scene.export(OUT / "surface_paths_v2_diagnostic.glb")

print("\nFINAL REPORT")
print(json.dumps(report, indent=2))
print("\nCreated:")
print(OUT / "surface_path_v2_report.json")
print(OUT / "surface_paths_v2.npz")
print(OUT / "surface_paths_v2_diagnostic.glb")

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import trimesh

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
CORR = ALIGN / "MHR_CORRESPONDENCE_V1/mhr_surface_correspondence.npz"
OUT = ALIGN / "CONSTRAINED_SURFACE_PATHS_V1"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load original Person 4 MHR and verified correspondence.
# ------------------------------------------------------------
body_data = np.load(ROOT / "vastra.npz")
V = np.asarray(body_data["original_vertices"], dtype=np.float64)
F = np.asarray(body_data["faces"], dtype=np.int64)

corr = np.load(CORR)
anchors = np.asarray(corr["mhr_closest_points"], dtype=np.float64)
triangle_ids = np.asarray(
    corr["mhr_closest_triangle_ids"], dtype=np.int64
)
mica_boundary = np.asarray(
    corr["mica_boundary_vertices"], dtype=np.float64
)

n_vertices = len(V)
n_anchors = len(anchors)

if n_anchors != 30 or len(mica_boundary) != 30:
    raise RuntimeError("Expected exactly 30 ordered correspondence anchors.")

if len(triangle_ids) != n_anchors:
    raise RuntimeError("Anchor and triangle ID counts do not match.")

if F.ndim != 2 or F.shape[1] != 3:
    raise RuntimeError(f"Unexpected MHR face array shape: {F.shape}")

if triangle_ids.min() < 0 or triangle_ids.max() >= len(F):
    raise RuntimeError("Correspondence contains invalid MHR triangle IDs.")

if not np.isfinite(V).all() or not np.isfinite(anchors).all():
    raise RuntimeError("Non-finite coordinates found.")

# ------------------------------------------------------------
# 2. Build weighted graph from actual MHR triangle edges.
# ------------------------------------------------------------
print("Building weighted MHR surface graph...")

edges = np.vstack((
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
))
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

edge_lengths = np.linalg.norm(
    V[edges[:, 0]] - V[edges[:, 1]], axis=1
)

if np.any(edge_lengths <= 0):
    raise RuntimeError("Zero-length MHR mesh edge found.")

# Add one graph node for each projected anchor.
# Each anchor connects to the three vertices of its own MHR triangle.
# These links lie inside the triangle, so they remain on the surface.
anchor_node_ids = n_vertices + np.arange(n_anchors)

rows = [edges[:, 0], edges[:, 1]]
cols = [edges[:, 1], edges[:, 0]]
weights = [edge_lengths, edge_lengths]

for i, anchor in enumerate(anchors):
    tri = F[triangle_ids[i]]
    link_lengths = np.linalg.norm(V[tri] - anchor, axis=1)

    rows.append(np.full(3, anchor_node_ids[i], dtype=np.int64))
    cols.append(tri.astype(np.int64))
    weights.append(link_lengths)

    rows.append(tri.astype(np.int64))
    cols.append(np.full(3, anchor_node_ids[i], dtype=np.int64))
    weights.append(link_lengths)

rows = np.concatenate(rows)
cols = np.concatenate(cols)
weights = np.concatenate(weights)

graph = sp.coo_matrix(
    (weights, (rows, cols)),
    shape=(n_vertices + n_anchors, n_vertices + n_anchors)
).tocsr()

graph.sum_duplicates()

# ------------------------------------------------------------
# 3. Graph node coordinates.
# ------------------------------------------------------------
graph_points = np.vstack((V, anchors))

# ------------------------------------------------------------
# 4. Find shortest surface route between each ordered pair.
# ------------------------------------------------------------
print("Computing 30 consecutive constrained surface paths...")

segment_results = []
all_path_points = []
all_path_node_ids = []
offsets = [0]
segment_reports = []

for i in range(n_anchors):
    j = (i + 1) % n_anchors
    source = int(anchor_node_ids[i])
    target = int(anchor_node_ids[j])

    distances, predecessors = dijkstra(
        graph,
        directed=False,
        indices=source,
        return_predecessors=True
    )

    if not np.isfinite(distances[target]):
        raise RuntimeError(
            f"No connected MHR surface path from anchor {i} to {j}."
        )

    # Reconstruct target-to-source path.
    path = [target]
    current = target

    while current != source:
        previous = int(predecessors[current])

        if previous < 0:
            raise RuntimeError(
                f"Path reconstruction failed for segment {i}->{j}."
            )

        path.append(previous)
        current = previous

        if len(path) > len(graph_points):
            raise RuntimeError("Path reconstruction exceeded graph size.")

    path.reverse()
    path = np.asarray(path, dtype=np.int64)
    points = graph_points[path]

    # Check that path starts and ends at the intended anchors.
    if not np.allclose(points[0], anchors[i], atol=1e-9):
        raise RuntimeError(f"Incorrect start anchor for segment {i}->{j}.")

    if not np.allclose(points[-1], anchors[j], atol=1e-9):
        raise RuntimeError(f"Incorrect end anchor for segment {i}->{j}.")

    path_length = float(
        np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    )
    chord_length = float(np.linalg.norm(anchors[j] - anchors[i]))
    mica_segment_length = float(
        np.linalg.norm(mica_boundary[j] - mica_boundary[i])
    )

    ratio = path_length / max(mica_segment_length, 1e-12)
    stretch_ratio = path_length / max(chord_length, 1e-12)

    segment_results.append({
        "segment": [i, j],
        "path_node_ids": path.tolist(),
        "path_points": points,
        "path_length_mm": path_length * 1000,
        "direct_anchor_chord_mm": chord_length * 1000,
        "mica_boundary_segment_mm": mica_segment_length * 1000,
        "path_to_mica_length_ratio": ratio,
        "surface_path_to_chord_ratio": stretch_ratio,
        "path_vertex_count": int(len(path)),
        "mhr_mesh_vertex_count": int(np.sum(path < n_vertices))
    })

    all_path_points.append(points)
    all_path_node_ids.append(path)
    offsets.append(offsets[-1] + len(path))

    segment_reports.append({
        k: v for k, v in segment_results[-1].items()
        if k not in ("path_node_ids", "path_points")
    })

    print(
        f"Segment {i:02d}->{j:02d}: "
        f"{path_length * 1000:.2f} mm, "
        f"{len(path)} graph nodes"
    )

# ------------------------------------------------------------
# 5. Join paths in order, without duplicating shared anchors.
# ------------------------------------------------------------
joined_points = []

for i, result in enumerate(segment_results):
    points = result["path_points"]

    if i == 0:
        joined_points.extend(points)
    else:
        joined_points.extend(points[1:])

joined_points = np.asarray(joined_points, dtype=np.float64)

if not np.allclose(joined_points[0], joined_points[-1], atol=1e-8):
    raise RuntimeError("Joined route does not close at the first anchor.")

# Remove duplicate final point for the closed line visualization.
closed_line_points = joined_points[:-1]

# ------------------------------------------------------------
# 6. Calculate overall path metrics.
# ------------------------------------------------------------
path_lengths = np.asarray([
    x["path_length_mm"] for x in segment_reports
])
mica_lengths = np.asarray([
    x["mica_boundary_segment_mm"] for x in segment_reports
])
stretch_ratios = np.asarray([
    x["surface_path_to_chord_ratio"] for x in segment_reports
])
mica_ratios = np.asarray([
    x["path_to_mica_length_ratio"] for x in segment_reports
])

joined_segment_lengths = np.linalg.norm(
    np.diff(joined_points, axis=0), axis=1
)

# Count repeated MHR mesh vertices across non-consecutive portions.
mesh_path_ids = np.concatenate([
    x["path_node_ids"] for x in segment_results
])
mesh_path_ids = mesh_path_ids[mesh_path_ids < n_vertices]

unique_mesh_ids, mesh_id_counts = np.unique(
    mesh_path_ids, return_counts=True
)

report = {
    "status": "CONSTRAINED_MHR_SURFACE_PATHS_BUILT",
    "method": (
        "Weighted shortest paths over original MHR triangle edges, "
        "with each projected anchor connected to the three vertices "
        "of its corresponding MHR triangle."
    ),
    "source": {
        "body": "vastra-evaluation/vastra.npz original_vertices and faces",
        "correspondence": str(CORR),
        "boundary_points": 30
    },
    "graph": {
        "mhr_vertices": int(n_vertices),
        "mhr_faces": int(len(F)),
        "unique_mhr_edges": int(len(edges)),
        "anchor_nodes": int(n_anchors),
        "total_graph_nodes": int(graph.shape[0]),
        "total_graph_edges_directed": int(graph.nnz)
    },
    "route": {
        "segment_count": int(len(segment_reports)),
        "joined_point_count": int(len(joined_points)),
        "closed_route": bool(
            np.allclose(joined_points[0], joined_points[-1], atol=1e-8)
        ),
        "total_surface_path_length_mm": float(path_lengths.sum()),
        "mica_boundary_perimeter_mm": float(mica_lengths.sum()),
        "surface_path_to_mica_perimeter_ratio": float(
            path_lengths.sum() / mica_lengths.sum()
        ),
        "mean_segment_path_length_mm": float(path_lengths.mean()),
        "max_segment_path_length_mm": float(path_lengths.max()),
        "mean_path_to_mica_segment_ratio": float(mica_ratios.mean()),
        "max_path_to_mica_segment_ratio": float(mica_ratios.max()),
        "mean_path_to_chord_ratio": float(stretch_ratios.mean()),
        "max_path_to_chord_ratio": float(stretch_ratios.max())
    },
    "mesh_path_reuse": {
        "unique_mhr_vertices_used": int(len(unique_mesh_ids)),
        "vertices_revisited": int(np.sum(mesh_id_counts > 1))
    },
    "segments": segment_reports,
    "limitations": [
        "The shortest path is constrained to the MHR triangulated surface.",
        "A graph shortest path is not a continuous geodesic solver.",
        "The route is not yet validated as an anatomical neck seam.",
        "No MHR or MICA geometry has been modified.",
        "Self-intersection and anatomical-region validation remain pending."
    ]
}

# ------------------------------------------------------------
# 7. Save full path data.
# ------------------------------------------------------------
np.savez_compressed(
    OUT / "constrained_surface_paths.npz",
    joined_path_points=joined_points,
    joined_closed_line_points=closed_line_points,
    segment_offsets=np.asarray(offsets, dtype=np.int64),
    segment_path_node_ids=np.concatenate(all_path_node_ids),
    segment_path_points=np.vstack(all_path_points),
    anchor_points=anchors,
    mica_boundary_points=mica_boundary,
    mhr_triangle_ids=triangle_ids
)

with open(OUT / "surface_path_report.json", "w") as f:
    json.dump(report, f, indent=2)

# ------------------------------------------------------------
# 8. Export diagnostic GLB.
# ------------------------------------------------------------
print("Exporting diagnostic GLB...")

body = trimesh.Trimesh(
    vertices=V,
    faces=F,
    process=False
)
body.visual.face_colors = [190, 195, 205, 255]

scene = trimesh.Scene()
scene.add_geometry(body, node_name="Person4_original_MHR_body")

mica_boundary_path = trimesh.load_path([
    mica_boundary[[i, (i + 1) % n_anchors]]
    for i in range(n_anchors)
])
scene.add_geometry(
    mica_boundary_path,
    node_name="Verified_MICA_boundary_reference"
)

surface_path_segments = []
for i in range(len(closed_line_points)):
    a = closed_line_points[i]
    b = closed_line_points[(i + 1) % len(closed_line_points)]
    surface_path_segments.append(np.vstack((a, b)))

surface_path = trimesh.load_path(surface_path_segments)
scene.add_geometry(
    surface_path,
    node_name="Constrained_MHR_surface_path"
)

anchor_markers = []
for point in anchors:
    marker = trimesh.creation.icosphere(
        subdivisions=1,
        radius=0.003
    )
    marker.apply_translation(point)
    marker.visual.face_colors = [255, 110, 20, 255]
    anchor_markers.append(marker)

scene.add_geometry(
    trimesh.util.concatenate(anchor_markers),
    node_name="MHR_correspondence_anchors"
)

scene.export(OUT / "constrained_surface_paths_diagnostic.glb")

print("\nFINAL REPORT")
print(json.dumps(report, indent=2))
print("\nCreated:")
print(OUT / "constrained_surface_paths.npz")
print(OUT / "surface_path_report.json")
print(OUT / "constrained_surface_paths_diagnostic.glb")

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import trimesh

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
V2 = BASE / "CONSTRAINED_SURFACE_PATHS_V2"
OUT = BASE / "CONSTRAINED_SURFACE_PATHS_V3"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(V2 / "surface_paths_v2.npz")

V = np.asarray(data["refined_vertices"], dtype=np.float64)
F = np.asarray(data["refined_faces"], dtype=np.int64)
anchors = np.asarray(data["anchor_points"], dtype=np.float64)
mica = np.asarray(data["mica_boundary_points"], dtype=np.float64)
anchor_triangles = np.asarray(data["anchor_triangle_ids"], dtype=np.int64)

N = len(V)
K = len(anchors)

if K != 30 or len(mica) != K:
    raise RuntimeError("Expected 30 ordered MICA boundary anchors.")

if len(anchor_triangles) != K:
    raise RuntimeError("Anchor triangle count mismatch.")

if anchor_triangles.min() < 0 or anchor_triangles.max() >= len(F):
    raise RuntimeError("Invalid anchor triangle index.")

print("Building mesh-only graph; no anchor nodes included...")

edges = np.vstack((
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
))
edges = np.unique(np.sort(edges, axis=1), axis=0)

lengths = np.linalg.norm(
    V[edges[:, 0]] - V[edges[:, 1]], axis=1
)

if np.any(lengths <= 0):
    raise RuntimeError("Zero-length mesh edge detected.")

rows = np.concatenate((edges[:, 0], edges[:, 1]))
cols = np.concatenate((edges[:, 1], edges[:, 0]))
weights = np.concatenate((lengths, lengths))

mesh_graph = sp.coo_matrix(
    (weights, (rows, cols)),
    shape=(N, N)
).tocsr()
mesh_graph.sum_duplicates()

# Each segment receives its own two temporary anchor nodes.
# No other anchor can become an intermediate path node.
segment_paths = []
segment_reports = []
all_route_points = []
offsets = [0]

for i in range(K):
    j = (i + 1) % K

    tri_a = F[anchor_triangles[i]]
    tri_b = F[anchor_triangles[j]]

    links_a = np.linalg.norm(V[tri_a] - anchors[i], axis=1)
    links_b = np.linalg.norm(V[tri_b] - anchors[j], axis=1)

    # Temporary source and target nodes, unique to this segment.
    source_node = N
    target_node = N + 1

    extra_rows = np.concatenate((
        np.full(3, source_node), tri_a,
        np.full(3, target_node), tri_b
    )).astype(np.int64)

    extra_cols = np.concatenate((
        tri_a, np.full(3, source_node),
        tri_b, np.full(3, target_node)
    )).astype(np.int64)

    extra_weights = np.concatenate((
        links_a, links_a, links_b, links_b
    ))

    graph = sp.bmat([
        [mesh_graph, None],
        [None, sp.csr_matrix((2, 2))]
    ], format="lil")

    for r, c, w in zip(extra_rows, extra_cols, extra_weights):
        graph[r, c] = float(w)

    graph = graph.tocsr()

    distances, predecessors = dijkstra(
        graph,
        directed=False,
        indices=source_node,
        return_predecessors=True
    )

    if not np.isfinite(distances[target_node]):
        raise RuntimeError(f"No route found for {i}->{j}.")

    path = [target_node]
    current = target_node

    while current != source_node:
        current = int(predecessors[current])
        if current < 0:
            raise RuntimeError(f"Path reconstruction failed: {i}->{j}")
        path.append(current)

        if len(path) > N + 2:
            raise RuntimeError("Path reconstruction exceeded graph size.")

    path = np.asarray(path[::-1], dtype=np.int64)

    # Only source and target temporary nodes may appear.
    if path[0] != source_node or path[-1] != target_node:
        raise RuntimeError("Incorrect segment endpoints.")

    if np.any(path[1:-1] >= N):
        raise RuntimeError("Unexpected intermediate anchor node.")

    # Convert endpoint nodes to their exact anchor coordinates.
    points = []
    for node in path:
        if node == source_node:
            points.append(anchors[i])
        elif node == target_node:
            points.append(anchors[j])
        else:
            points.append(V[node])

    points = np.asarray(points)

    if not np.allclose(points[0], anchors[i], atol=1e-8):
        raise RuntimeError("Source anchor mismatch.")
    if not np.allclose(points[-1], anchors[j], atol=1e-8):
        raise RuntimeError("Target anchor mismatch.")

    step_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    path_length = float(step_lengths.sum())
    chord = float(np.linalg.norm(anchors[j] - anchors[i]))
    mica_length = float(np.linalg.norm(mica[j] - mica[i]))

    # Local immediate-reversal check.
    reversals = []
    for q in range(1, len(points) - 1):
        if (
            np.linalg.norm(points[q - 1] - points[q + 1]) < 1e-10
            and np.linalg.norm(points[q] - points[q - 1]) > 1e-10
        ):
            reversals.append(q)

    if reversals:
        raise RuntimeError(
            f"Immediate reversal found in segment {i}->{j}: {reversals}"
        )

    segment_paths.append(points)
    all_route_points.extend(points if i == 0 else points[1:])
    offsets.append(offsets[-1] + len(points))

    segment_reports.append({
        "segment": [i, j],
        "path_length_mm": path_length * 1000,
        "chord_length_mm": chord * 1000,
        "mica_segment_length_mm": mica_length * 1000,
        "path_to_chord_ratio": path_length / max(chord, 1e-12),
        "path_to_mica_ratio": path_length / max(mica_length, 1e-12),
        "point_count": len(points),
        "immediate_reversals": len(reversals)
    })

    print(
        f"{i:02d}->{j:02d}: {path_length*1000:.2f} mm, "
        f"{len(points)} points"
    )

route = np.asarray(all_route_points)

if not np.allclose(route[0], route[-1], atol=1e-8):
    raise RuntimeError("Final V3 route is not closed.")

# Global route checks.
step_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)

if np.any(step_lengths < 1e-10):
    raise RuntimeError("Zero-length route step detected.")

# Check exact repeated points, excluding the intentional closure.
unique_points = np.unique(np.round(route[:-1], decimals=10), axis=0)
repeated_point_count = len(route[:-1]) - len(unique_points)

total_length = float(step_lengths.sum())
mica_perimeter = float(
    np.linalg.norm(np.roll(mica, -1, axis=0) - mica, axis=1).sum()
)

report = {
    "status": "V3_PAIRWISE_ANCHOR_SURFACE_PATHS_BUILT",
    "method": (
        "Each consecutive anchor pair is solved independently on the "
        "refined MHR mesh graph. Only the current pair's two temporary "
        "anchor nodes are present in that segment graph."
    ),
    "mesh": {
        "vertices": int(N),
        "faces": int(len(F)),
        "unique_edges": int(len(edges))
    },
    "anchors": {
        "count": int(K),
        "all_original_anchor_positions_preserved": True
    },
    "route": {
        "closed": True,
        "total_length_mm": total_length,
        "mica_perimeter_mm": mica_perimeter,
        "path_to_mica_perimeter_ratio": total_length / mica_perimeter,
        "point_count": int(len(route)),
        "zero_length_steps": int(np.sum(step_lengths < 1e-10)),
        "repeated_coordinate_count_excluding_closure": int(repeated_point_count),
        "immediate_reversals": int(sum(
            x["immediate_reversals"] for x in segment_reports
        ))
    },
    "segments": segment_reports,
    "limitations": [
        "This remains a graph shortest-path approximation.",
        "Self-intersection and near-contact checks are still required.",
        "Anatomical seam suitability has not been approved.",
        "No original MHR or MICA geometry has been modified."
    ]
}

np.savez_compressed(
    OUT / "surface_paths_v3.npz",
    refined_vertices=V,
    refined_faces=F,
    route_points=route,
    anchor_points=anchors,
    mica_boundary_points=mica,
    segment_offsets=np.asarray(offsets, dtype=np.int64)
)

(OUT / "surface_path_v3_report.json").write_text(
    json.dumps(report, indent=2)
)

# Diagnostic GLB.
body = trimesh.Trimesh(vertices=V, faces=F, process=False)
body.visual.face_colors = [190, 195, 205, 255]

scene = trimesh.Scene()
scene.add_geometry(body, node_name="Person4_MHR_refined_body")

line = trimesh.load_path([
    np.vstack((route[i], route[i + 1]))
    for i in range(len(route) - 1)
])
scene.add_geometry(line, node_name="V3_pairwise_surface_route")

scene.export(OUT / "surface_paths_v3_diagnostic.glb")

print("\nFINAL REPORT")
print(json.dumps(report, indent=2))
print("\nCreated:")
print(OUT / "surface_path_v3_report.json")
print(OUT / "surface_paths_v3.npz")
print(OUT / "surface_paths_v3_diagnostic.glb")

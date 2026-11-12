import numpy as np
import trimesh

from pathlib import Path
from collections import Counter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

print("========== LOADING INPUTS ==========")

mesh = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

seam = np.load(OUT / "ordered_seam_correspondence.npz")
projected = seam["mica_projected_points"].astype(np.float64)
triangle_ids = seam["mica_triangle_ids"].astype(np.int64)

print("MICA vertices:", len(V))
print("MICA faces:", len(F))
print("Projected seam points:", len(projected))

print("\n========== ANCHOR ANALYSIS ==========")

anchors = []
anchor_errors = []

for point, face_id in zip(projected, triangle_ids):
    tri = F[face_id]
    distances = np.linalg.norm(V[tri] - point, axis=1)
    best = int(np.argmin(distances))

    anchors.append(int(tri[best]))
    anchor_errors.append(float(distances[best]))

anchors = np.asarray(anchors, dtype=np.int64)
anchor_errors = np.asarray(anchor_errors)

counts = Counter(anchors.tolist())

print("Total anchors:", len(anchors))
print("Unique anchors:", len(counts))
print("Repeated anchor IDs:", {
    k: v for k, v in counts.items() if v > 1
})
print("Consecutive duplicate anchors:", int(np.sum(anchors[:-1] == anchors[1:])))
print("First/last anchor equal:", bool(anchors[0] == anchors[-1]))
print("Anchor error mean (mm):", anchor_errors.mean() * 1000)
print("Anchor error max (mm):", anchor_errors.max() * 1000)

print("\n========== BUILDING MICA EDGE GRAPH ==========")

edge_pairs = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])

edge_pairs = np.unique(np.sort(edge_pairs, axis=1), axis=0)

edge_lengths = np.linalg.norm(
    V[edge_pairs[:, 0]] - V[edge_pairs[:, 1]],
    axis=1
)

curve_tree = cKDTree(projected)
midpoints = (V[edge_pairs[:, 0]] + V[edge_pairs[:, 1]]) / 2
curve_distances, _ = curve_tree.query(midpoints, k=1)

scale = 0.015
costs = edge_lengths * (1.0 + (curve_distances / scale) ** 2)

rows = np.concatenate([edge_pairs[:, 0], edge_pairs[:, 1]])
cols = np.concatenate([edge_pairs[:, 1], edge_pairs[:, 0]])
weights = np.concatenate([costs, costs])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

print("Graph edges:", len(edge_pairs))

print("\n========== ROUTING EACH ANCHOR SEGMENT ==========")

path = []
segment_lengths = []
segment_revisits = []

for i in range(len(anchors)):
    start = int(anchors[i])
    end = int(anchors[(i + 1) % len(anchors)])

    if start == end:
        segment = [start]
    else:
        distances, predecessors = dijkstra(
            graph,
            directed=False,
            indices=start,
            return_predecessors=True
        )

        if not np.isfinite(distances[end]):
            raise RuntimeError(f"No route for segment {i}: {start} -> {end}")

        segment = [end]
        current = end

        while current != start:
            current = int(predecessors[current])
            if current < 0:
                raise RuntimeError(f"Path reconstruction failed at segment {i}")
            segment.append(current)

        segment.reverse()

    segment_lengths.append(len(segment))

    if len(segment) != len(set(segment)):
        segment_revisits.append(i)

    if path:
        path.extend(segment[1:])
    else:
        path.extend(segment)

    if (i + 1) % 25 == 0:
        print(f"Processed {i + 1}/{len(anchors)} segments")

clean_path = []

for vertex in path:
    if not clean_path or clean_path[-1] != vertex:
        clean_path.append(vertex)

if clean_path and clean_path[-1] == clean_path[0]:
    clean_path.pop()

path = np.asarray(clean_path, dtype=np.int64)

path_counts = Counter(path.tolist())
repeated = {
    vertex: count
    for vertex, count in path_counts.items()
    if count > 1
}

print("\n========== FINAL PATH DIAGNOSTICS ==========")
print("Raw concatenated path length:", len(clean_path))
print("Final path length:", len(path))
print("Unique path vertices:", len(np.unique(path)))
print("Repeated path vertices:", len(repeated))
print("Repeated vertex examples:", list(repeated.items())[:30])
print("Shortest segment length:", min(segment_lengths))
print("Longest segment length:", max(segment_lengths))
print("Mean segment length:", float(np.mean(segment_lengths)))
print("Segments with internal revisits:", segment_revisits)
print("Path passes original safety condition:",
      len(path) >= 20 and len(np.unique(path)) == len(path))

print("\n========== FIRST REPEATED VERTEX LOCATIONS ==========")

for vertex in list(repeated.keys())[:10]:
    positions = np.where(path == vertex)[0]
    print(f"Vertex {vertex}: positions {positions.tolist()}")

print("\nNo mesh was cut or modified.")

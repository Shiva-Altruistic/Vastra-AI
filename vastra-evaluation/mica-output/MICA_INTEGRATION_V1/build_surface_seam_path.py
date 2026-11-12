import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from collections import Counter

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{P}/mica_head_person4_aligned.obj",
    force="mesh", process=False
)
V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

D = np.load(f"{P}/ordered_seam_correspondence.npz")
points = np.asarray(D["mica_projected_points"], dtype=np.float64)
tri_ids = np.asarray(D["mica_triangle_ids"], dtype=np.int64)

# Restrict the graph to the main head component.
num_components, face_labels = __import__("igl").facet_components(
    F.astype(np.int32)
)
face_labels = np.asarray(face_labels).reshape(-1)
main_faces = F[face_labels == 0]
main_vertex_ids = np.unique(main_faces)
local_map = np.full(len(V), -1, dtype=np.int64)
local_map[main_vertex_ids] = np.arange(len(main_vertex_ids))

# Build the undirected mesh-edge graph.
edges = np.vstack((
    main_faces[:, [0, 1]],
    main_faces[:, [1, 2]],
    main_faces[:, [2, 0]]
))
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

a = local_map[edges[:, 0]]
b = local_map[edges[:, 1]]
lengths = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)

rows = np.concatenate((a, b))
cols = np.concatenate((b, a))
data = np.concatenate((lengths, lengths))

from scipy.sparse import csr_matrix
graph = csr_matrix((data, (rows, cols)),
                   shape=(len(main_vertex_ids), len(main_vertex_ids)))

# Map each projected sample to its nearest main-component mesh vertex.
tree = cKDTree(V[main_vertex_ids])
nearest_dist, nearest_local = tree.query(points)
anchors = main_vertex_ids[nearest_local]

# Remove consecutive duplicate anchors, including duplicate closure.
anchor_list = []
for v in anchors:
    if not anchor_list or v != anchor_list[-1]:
        anchor_list.append(int(v))
if len(anchor_list) > 1 and anchor_list[0] == anchor_list[-1]:
    anchor_list.pop()

print("Projected samples:", len(points))
print("Unique consecutive anchors:", len(anchor_list))
print("Nearest-vertex distance mean/max:",
      float(nearest_dist.mean()), float(nearest_dist.max()))

# Compute shortest edge paths between consecutive anchors.
local_anchors = local_map[np.asarray(anchor_list)]
distances, predecessors = dijkstra(
    graph, directed=False, indices=local_anchors,
    return_predecessors=True
)

path = []
for i, source in enumerate(local_anchors):
    target = int(local_anchors[(i + 1) % len(local_anchors)])
    pred = predecessors[i]
    segment = [target]
    current = target

    while current != source:
        current = int(pred[current])
        if current < 0:
            raise RuntimeError(f"No mesh-edge path for anchor segment {i}")
        segment.append(current)

    segment.reverse()
    global_segment = main_vertex_ids[np.asarray(segment)]

    if path and path[-1] == int(global_segment[0]):
        path.extend(global_segment[1:].tolist())
    else:
        path.extend(global_segment.tolist())

# Close the path explicitly.
if path[-1] == path[0]:
    path.pop()

path = np.asarray(path, dtype=np.int64)
path_edges = np.sort(
    np.column_stack((path, np.roll(path, -1))), axis=1
)
unique_edges = np.unique(path_edges, axis=0)

degree = Counter(path_edges.reshape(-1).tolist())
degree_counts = Counter(degree.values())

# Measure how close projected samples are to the generated path vertices.
path_tree = cKDTree(V[path])
path_dist, _ = path_tree.query(points)

edge_lengths = np.linalg.norm(
    V[path] - V[np.roll(path, -1)], axis=1
)

print("\nSEAM PATH VALIDATION")
print("Path vertices:", len(path))
print("Unique path edges:", len(unique_edges))
print("Repeated path edges:", len(path_edges) - len(unique_edges))
print("Vertex degree distribution:", dict(sorted(degree_counts.items())))
print("Non-degree-2 vertices:", sum(d != 2 for d in degree.values()))
print("Path length (mesh units):", float(edge_lengths.sum()))
print("Projected-to-path vertex distance mean/max:",
      float(path_dist.mean()), float(path_dist.max()))

valid = (
    len(path) >= 3
    and len(unique_edges) == len(path_edges)
    and all(d == 2 for d in degree.values())
    and len(degree) == len(path)
)

print("CLOSED SIMPLE EDGE LOOP:", valid)

np.savez_compressed(
    f"{P}/surface_seam_path_candidate.npz",
    path_vertex_ids=path,
    path_edges=path_edges,
    anchor_vertex_ids=np.asarray(anchor_list),
    projected_points=points,
    nearest_vertex_distances=nearest_dist,
    projected_to_path_distances=path_dist,
    is_valid_simple_loop=np.asarray(valid)
)
print("Saved: surface_seam_path_candidate.npz")

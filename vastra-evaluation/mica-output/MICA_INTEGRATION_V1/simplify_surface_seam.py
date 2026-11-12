import numpy as np
import trimesh
from collections import Counter
from scipy.spatial import cKDTree

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{P}/mica_head_person4_aligned.obj",
    force="mesh", process=False
)
V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

D = np.load(f"{P}/surface_seam_path_candidate.npz")
path = D["path_vertex_ids"].astype(np.int64)
points = D["projected_points"]

# Build the set of valid mesh edges.
edges = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)
edge_set = set(map(tuple, edges.tolist()))

# Loop-erase repeated vertices in the open walk.
stack = []
positions = {}

for v in path:
    v = int(v)
    if v in positions:
        cut = positions[v]
        for removed in stack[cut + 1:]:
            positions.pop(removed, None)
        stack = stack[:cut + 1]
    else:
        positions[v] = len(stack)
        stack.append(v)

simple = np.asarray(stack, dtype=np.int64)

# Validate the implicit closing edge.
closed_edges = np.column_stack((simple, np.roll(simple, -1)))
normalized = np.sort(closed_edges, axis=1)
valid_mesh_edges = [tuple(e) in edge_set for e in normalized]

degree = Counter(closed_edges.reshape(-1).tolist())
degree_counts = Counter(degree.values())

# Distance from each projected sample to the simplified polyline.
A = V[simple]
B = np.roll(A, -1, axis=0)
AB = B - A
denom = np.maximum(np.sum(AB * AB, axis=1), 1e-20)

distances = []
for p in points:
    t = np.clip(np.sum((p - A) * AB, axis=1) / denom, 0, 1)
    closest = A + t[:, None] * AB
    distances.append(np.min(np.linalg.norm(closest - p, axis=1)))

distances = np.asarray(distances)

valid = (
    len(simple) >= 3
    and len(np.unique(simple)) == len(simple)
    and all(valid_mesh_edges)
    and len(degree) == len(simple)
    and all(d == 2 for d in degree.values())
)

print("Original path vertices:", len(path))
print("Simplified vertices:", len(simple))
print("Removed vertices:", len(path) - len(simple))
print("Degree distribution:", dict(sorted(degree_counts.items())))
print("All segments are actual mesh edges:", all(valid_mesh_edges))
print("Projected seam distance mean:", float(distances.mean()))
print("Projected seam distance P95:", float(np.percentile(distances, 95)))
print("Projected seam distance max:", float(distances.max()))
print("VALID SIMPLE CLOSED MESH LOOP:", valid)

np.savez_compressed(
    f"{P}/surface_seam_path_simplified.npz",
    path_vertex_ids=simple,
    projected_points=points,
    projected_to_path_distances=distances,
    is_valid_simple_loop=np.asarray(valid)
)
print("Saved: surface_seam_path_simplified.npz")

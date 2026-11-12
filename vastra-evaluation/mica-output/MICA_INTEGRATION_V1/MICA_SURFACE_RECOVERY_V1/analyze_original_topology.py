from pathlib import Path
import numpy as np
from collections import Counter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(
    "vastra-evaluation/mica-output/MICA_INTEGRATION_V1/"
    "MICA_SURFACE_RECOVERY_V1"
)

data = np.load(ROOT / "original_mica_reconstructed.npz")
V = data["vertices"]
F = data["faces"]

print("\n=== ORIGINAL MICA TOPOLOGY ===")
print("Vertices:", len(V))
print("Faces:", len(F))

# Check degenerate faces.
degenerate = (
    (F[:, 0] == F[:, 1]) |
    (F[:, 1] == F[:, 2]) |
    (F[:, 2] == F[:, 0])
)
print("Degenerate faces:", int(degenerate.sum()))

# Build face connectivity using shared edges.
edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])
edges = np.sort(edges, axis=1)

unique_edges, inverse, counts = np.unique(
    edges, axis=0, return_inverse=True, return_counts=True
)

face_ids = np.tile(np.arange(len(F)), 3)
edge_faces = [[] for _ in range(len(unique_edges))]

for face_id, edge_id in zip(face_ids, inverse):
    edge_faces[edge_id].append(face_id)

rows, cols = [], []

for linked_faces in edge_faces:
    if len(linked_faces) == 2:
        a, b = linked_faces
        rows.extend([a, b])
        cols.extend([b, a])

adj = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(len(F), len(F))
).tocsr()

n, labels = connected_components(adj, directed=False)

print("\nConnected face components:", n)

for cid in range(n):
    ids = np.where(labels == cid)[0]
    component_faces = F[ids]
    component_vertices = np.unique(component_faces)
    points = V[component_vertices]

    print(f"\nComponent {cid}")
    print("Faces:", len(ids))
    print("Vertices:", len(component_vertices))
    print("Centroid:", points.mean(axis=0).round(6))
    print("Bounds min:", points.min(axis=0).round(6))
    print("Bounds max:", points.max(axis=0).round(6))

print("\n=== EDGE INCIDENCE ===")
print("Unique edges:", len(unique_edges))
print("Boundary edges (1 face):", int(np.sum(counts == 1)))
print("Manifold edges (2 faces):", int(np.sum(counts == 2)))
print("Non-manifold edges (>2 faces):", int(np.sum(counts > 2)))

print("\n=== FACE ORIENTATION ===")
tri = V[F]
cross = np.cross(
    tri[:, 1] - tri[:, 0],
    tri[:, 2] - tri[:, 0]
)
areas = np.linalg.norm(cross, axis=1) * 0.5

print("Zero-area faces:", int(np.sum(areas < 1e-12)))
print("Minimum area:", float(areas.min()))
print("Mean area:", float(areas.mean()))

print("\n=== COMPLETE ===")

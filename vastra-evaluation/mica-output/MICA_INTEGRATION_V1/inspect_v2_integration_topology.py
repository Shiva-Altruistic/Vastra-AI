import numpy as np
import trimesh
from pathlib import Path
from collections import Counter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

P = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

d = np.load(P / "mica_head_surface_cut_candidate_v2.npz")

V = d["vertices"]
F = d["faces"]
I = d["index_map"]
seam_ids = d["seam_path_vertex_ids"]
seam_edges = d["seam_edges"]

print("========== V2 MICA CUT ==========")
print("Vertices:", len(V))
print("Faces:", len(F))
print("Original index map:", I.shape)
print("Unique original indices:", len(np.unique(I)))
print("Duplicated original indices:", len(I) - len(np.unique(I)))
print("Seam vertices:", len(seam_ids))
print("Seam edges:", len(seam_edges))
print("Seam IDs valid:", bool(np.all((seam_ids >= 0) & (seam_ids < len(V)))))

print("\n========== DUPLICATED VERTEX MAPPING ==========")
counts = Counter(I.tolist())
duplicates = [k for k, n in counts.items() if n > 1]
print("Duplicated source vertices:", len(duplicates))
print("First 20 duplicated source IDs:", duplicates[:20])

print("\n========== FACE COMPONENTS ==========")
edge_adjacency = trimesh.Trimesh(
    vertices=V, faces=F, process=False
).face_adjacency

rows = np.r_[edge_adjacency[:, 0], edge_adjacency[:, 1]]
cols = np.r_[edge_adjacency[:, 1], edge_adjacency[:, 0]]

G = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(len(F), len(F))
).tocsr()

ncomp, labels = connected_components(G, directed=False)
print("Connected face components:", ncomp)
print("Faces per component:", Counter(labels.tolist()).most_common())

print("\n========== BOUNDARY LOOPS ==========")
mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
edges = mesh.edges_sorted
unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary = unique[counts == 1]

print("Boundary edges:", len(boundary))

adj = {}
for a, b in boundary:
    adj.setdefault(int(a), []).append(int(b))
    adj.setdefault(int(b), []).append(int(a))

print("Boundary vertex degree distribution:",
      Counter(len(x) for x in adj.values()))

remaining = set(adj)
loops = []

while remaining:
    start = next(iter(remaining))
    loop = [start]
    previous = None
    current = start

    while True:
        candidates = [
            x for x in adj[current]
            if x != previous
        ]

        if not candidates:
            break

        nxt = candidates[0]

        if nxt == start:
            break

        if nxt in loop:
            break

        loop.append(nxt)
        previous, current = current, nxt

    loops.append(loop)
    remaining.difference_update(loop)

for i, loop in enumerate(loops):
    pts = V[loop]
    print(
        f"Loop {i}: vertices={len(loop)}, "
        f"bounds_min={pts.min(axis=0)}, "
        f"bounds_max={pts.max(axis=0)}, "
        f"centroid={pts.mean(axis=0)}"
    )

print("\n========== SEAM EDGE VALIDATION ==========")
print("Unique seam IDs:", len(np.unique(seam_ids)))
print("Seam edge shape:", seam_edges.shape)
print("First 10 seam edges:", seam_edges[:10].tolist())

print("\n========== RESULT ==========")
print("No source geometry modified.")

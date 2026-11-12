import numpy as np
from collections import defaultdict, deque
from pathlib import Path

root = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1/MICA_SURFACE_RECOVERY_V1")
data = np.load(root / "original_mica_reconstructed.npz")
V, F = data["vertices"], data["faces"]

edges = np.sort(np.vstack((F[:, [0,1]], F[:, [1,2]], F[:, [2,0]])), axis=1)
unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary = unique[counts == 1]

adj = defaultdict(set)
for a, b in boundary:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

remaining = set(adj)
groups = []
while remaining:
    start = next(iter(remaining))
    q = deque([start])
    remaining.remove(start)
    group = []
    while q:
        u = q.popleft()
        group.append(u)
        for v in adj[u]:
            if v in remaining:
                remaining.remove(v)
                q.append(v)
    groups.append(group)

print("=== ORIGINAL MICA BOUNDARY ANALYSIS ===")
print("Boundary edges:", len(boundary))
print("Boundary vertices:", len(adj))
print("Connected groups:", len(groups))

for i, group in enumerate(groups):
    p = V[group]
    degrees = defaultdict(int)
    for v in group:
        degrees[len(adj[v])] += 1
    print(f"\nGroup {i}: vertices={len(group)}, edges={sum(len(adj[v]) for v in group)//2}")
    print("Degree counts:", dict(sorted(degrees.items())))
    print("Centroid:", np.round(p.mean(axis=0), 6))
    print("Bounds min:", np.round(p.min(axis=0), 6))
    print("Bounds max:", np.round(p.max(axis=0), 6))

np.save(root / "original_boundary_edges.npy", boundary)
print("\nSaved original_boundary_edges.npy")

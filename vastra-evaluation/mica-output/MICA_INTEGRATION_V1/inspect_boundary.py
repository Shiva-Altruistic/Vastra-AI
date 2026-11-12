import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict, deque

root = Path("phase3_2/diagnostics/full_face_candidate")
faces = np.load("vastra-evaluation/vastra.npz")["faces"]
mask = np.load(root / "full_face_triangle_mask.npy").astype(bool)

selected = faces[mask]
edges = np.sort(np.vstack([
    selected[:, [0, 1]],
    selected[:, [1, 2]],
    selected[:, [2, 0]]
]), axis=1)

unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique[counts == 1]

adj = defaultdict(set)
for a, b in boundary_edges:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

degree_counts = Counter(len(v) for v in adj.values())
unvisited = set(adj)
components = []

while unvisited:
    start = unvisited.pop()
    component = {start}
    queue = deque([start])

    while queue:
        node = queue.popleft()
        for nxt in adj[node]:
            if nxt in unvisited:
                unvisited.remove(nxt)
                component.add(nxt)
                queue.append(nxt)

    components.append(component)

report = {
    "boundary_edges": int(len(boundary_edges)),
    "boundary_vertices": int(len(adj)),
    "boundary_vertex_degrees": dict(degree_counts),
    "boundary_components": [
        {
            "vertices": len(c),
            "closed_loop": all(len(adj[v]) == 2 for v in c),
            "branch_vertices": sum(len(adj[v]) > 2 for v in c),
            "end_vertices": sum(len(adj[v]) == 1 for v in c)
        }
        for c in sorted(components, key=len, reverse=True)
    ]
}

out = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1/boundary_topology.json")
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print(f"\nSaved: {out}")

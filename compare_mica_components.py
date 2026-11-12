import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

data = np.load(f"{ROOT}/mica_head_surface_cut_candidate_v2.npz")
V = data["vertices"]
F = data["faces"]

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])
V = V @ R + T

# Face-connected components
parent = np.arange(len(F))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    a, b = find(a), find(b)
    if a != b:
        parent[b] = a

owners = {}
for i, face in enumerate(F):
    for a, b in (
        (face[0], face[1]),
        (face[1], face[2]),
        (face[2], face[0])
    ):
        key = tuple(sorted((int(a), int(b))))
        owners.setdefault(key, []).append(i)

for fs in owners.values():
    for f in fs[1:]:
        union(fs[0], f)

groups = {}
for i in range(len(F)):
    groups.setdefault(find(i), []).append(i)

components = sorted(groups.values(), key=len, reverse=True)

for cid, face_ids in enumerate(components):
    faces = F[face_ids]
    mesh = trimesh.Trimesh(vertices=V, faces=faces, process=False)

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    boundary = edges[counts[inverse] == 1]

    graph = {}
    for a, b in boundary:
        graph.setdefault(int(a), set()).add(int(b))
        graph.setdefault(int(b), set()).add(int(a))

    remaining = set(graph)
    loops = []
    while remaining:
        start = min(remaining)
        loop = [start]
        previous = None
        current = start
        while True:
            options = graph[current] - (
                {previous} if previous is not None else set()
            )
            nxt = min(options)
            if nxt == start:
                break
            loop.append(nxt)
            previous, current = current, nxt
        loops.append(np.asarray(loop))
        remaining.difference_update(loop)

    neck = next((x for x in loops if len(x) == 106), None)

    print(f"\nCOMPONENT {cid}")
    print("  Faces:", len(faces))
    print("  Boundary loops:", sorted(map(len, loops)))
    print("  Winding consistent:", mesh.is_winding_consistent)
    print("  Bounds:", np.round(mesh.bounds, 5))

    if neck is not None:
        print("  Neck boundary centroid:", np.round(V[neck].mean(axis=0), 5))
        print("  Neck boundary perimeter (mm):",
              round(np.linalg.norm(
                  np.roll(V[neck], -1, axis=0) - V[neck], axis=1
              ).sum() * 1000, 2))

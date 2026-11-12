import numpy as np

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mhr = np.load("vastra-evaluation/vastra.npz")
mica = np.load(f"{ROOT}/mica_head_surface_cut_candidate_v2.npz")
seam = np.load(f"{ROOT}/ordered_seam_correspondence.npz")

mask = np.load(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
).astype(bool)

def directed_boundary(faces):
    directed = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(directed, axis=1)
    _, inv, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    return directed[counts[inv] == 1]

def compare(ids, directed_edges):
    edge_map = {
        tuple(sorted(map(int, e))): tuple(map(int, e))
        for e in directed_edges
    }
    same = 0
    opposite = 0
    missing = 0

    for i in range(len(ids)):
        a = int(ids[i])
        b = int(ids[(i + 1) % len(ids)])
        actual = edge_map.get(tuple(sorted((a, b))))
        if actual is None:
            missing += 1
        elif actual == (a, b):
            same += 1
        else:
            opposite += 1

    return same, opposite, missing

body_faces = mhr["faces"][~mask]
body_ids = seam["mhr_boundary_vertex_ids"].astype(int)
body_directed = directed_boundary(body_faces)

print("MHR ordered boundary:")
print("  Forward:", compare(body_ids, body_directed))
print("  Reverse:", compare(body_ids[::-1], body_directed))

# Exact selected component 0, not the global loop numbering.
faces = mica["faces"]
components_graph = {}
for fi, face in enumerate(faces):
    for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
        key = tuple(sorted((int(a), int(b))))
        components_graph.setdefault(key, []).append(fi)

parent = np.arange(len(faces))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

for owners in components_graph.values():
    for f in owners[1:]:
        union(owners[0], f)

groups = {}
for i in range(len(faces)):
    groups.setdefault(find(i), []).append(i)

primary_ids = max(groups.values(), key=len)
primary_faces = faces[primary_ids]
mica_directed = directed_boundary(primary_faces)

undirected = np.sort(mica_directed, axis=1)
unique, counts = np.unique(undirected, axis=0, return_counts=True)
boundary_edges = mica_directed[counts[np.searchsorted(unique, undirected, axis=0)] == 1] if False else mica_directed

graph = {}
for a, b in boundary_edges:
    graph.setdefault(int(a), set()).add(int(b))
    graph.setdefault(int(b), set()).add(int(a))

remaining = set(graph)
loops = []
while remaining:
    start = min(remaining)
    loop = [start]
    prev, cur = None, start
    while True:
        nxt = min(graph[cur] - ({prev} if prev is not None else set()))
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
    loops.append(np.asarray(loop, dtype=int))
    remaining.difference_update(loop)

print("\nSelected MICA component:")
print("  Faces:", len(primary_ids))
for loop in loops:
    if len(loop) == 106:
        print("  106-point boundary:", compare(loop, mica_directed))
        print("  Reverse traversal:", compare(loop[::-1], mica_directed))

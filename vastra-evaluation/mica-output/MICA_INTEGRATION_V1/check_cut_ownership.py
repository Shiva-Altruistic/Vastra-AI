import numpy as np
from pathlib import Path
from collections import Counter, defaultdict, deque

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
d = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
V = d["vertices"]
F = d["faces"].astype(np.int64)

# Find boundary loops.
edge_faces = defaultdict(list)
for fi, tri in enumerate(F):
    for a, b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
        edge_faces[tuple(sorted((int(a),int(b))))].append(fi)

boundary_edges = [e for e, fs in edge_faces.items() if len(fs) == 1]
adj = defaultdict(set)
for a,b in boundary_edges:
    adj[a].add(b)
    adj[b].add(a)

unseen = set(adj)
loops = []
while unseen:
    start = min(unseen)
    comp = {start}
    stack = [start]
    unseen.remove(start)
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in unseen:
                unseen.remove(v)
                comp.add(v)
                stack.append(v)
    loops.append(sorted(comp))

# Connected components of faces, joined by shared edges.
face_adj = defaultdict(set)
for fs in edge_faces.values():
    if len(fs) == 2:
        a,b = fs
        face_adj[a].add(b)
        face_adj[b].add(a)

face_component = np.full(len(F), -1, dtype=int)
component_sizes = []
cid = 0

for seed in range(len(F)):
    if face_component[seed] != -1:
        continue
    q = deque([seed])
    face_component[seed] = cid
    count = 0
    while q:
        f = q.popleft()
        count += 1
        for n in face_adj[f]:
            if face_component[n] == -1:
                face_component[n] = cid
                q.append(n)
    component_sizes.append(count)
    cid += 1

print("FACE CONNECTED COMPONENTS")
for i, n in enumerate(sorted(component_sizes, reverse=True)):
    print(f"  component size {i}: {n} faces")
print("Total components:", len(component_sizes))

print("\nBOUNDARY LOOP OWNERSHIP")
for li, loop in enumerate(sorted(loops, key=len, reverse=True)):
    owners = Counter()
    adjacent_faces = set()
    for a,b in zip(loop, loop[1:] + loop[:1]):
        fs = edge_faces.get(tuple(sorted((a,b))), [])
        if fs:
            adjacent_faces.update(fs)
            owners[int(face_component[fs[0]])] += 1

    print(f"\nLoop {li}: {len(loop)} vertices")
    print("  adjacent face components:", dict(owners))
    print("  adjacent face count:", len(adjacent_faces))
    xyz = V[np.asarray(loop)]
    print("  centroid:", np.round(xyz.mean(axis=0), 6))
    print("  bounds:", np.round(xyz.min(axis=0), 6), np.round(xyz.max(axis=0), 6))

print("\nBOUNDARY EDGE OWNERSHIP")
for size in sorted(set(map(len, loops)), reverse=True):
    print(f"  loops with {size} vertices:", sum(len(x)==size for x in loops))

print("\nNo files modified.")

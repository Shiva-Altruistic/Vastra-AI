import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from scipy.spatial import cKDTree

D = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
RDIR = D / "MICA_RESTORATION_V1"

d = np.load(RDIR / "mica_head_restored_v1.npz")
s = np.load(D / "ordered_seam_correspondence.npz")

V = d["vertices"].astype(float)
F = d["faces"].astype(int)

R = np.diag([1., -1., -1.])
t = np.array([-0.05790154864113131, -0.8944844612772209, -2.4227278223645987])
V = V @ R + t
P = s["mica_projected_points"].astype(float) @ R + t
B = s["mhr_boundary_points"].astype(float) @ R + t

edge_counts = Counter()
for tri in F:
    for a, b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
        edge_counts[tuple(sorted((int(a),int(b))))] += 1

adj = defaultdict(set)
for (a,b), count in edge_counts.items():
    if count == 1:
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

def ordered_loop(ids):
    ids = set(ids)
    start = min(ids)
    result = [start]
    prev, cur = None, start
    while True:
        nxt = [x for x in adj[cur] if x != prev and x in ids]
        if not nxt:
            break
        x = nxt[0]
        if x == start:
            break
        if x in result:
            break
        result.append(x)
        prev, cur = cur, x
    return np.array(result, dtype=int)

def report(label, a, b):
    dist, _ = cKDTree(b).query(a)
    print(label)
    print("  mean / median / p95 / max mm:",
          np.round([
              dist.mean()*1000,
              np.median(dist)*1000,
              np.percentile(dist,95)*1000,
              dist.max()*1000
          ], 3).tolist())

print("RESTORED HEAD IN EXPORT FRAME")
print("V3 projected seam bounds:", np.round(P.min(0),5), np.round(P.max(0),5))
print("MHR boundary bounds:", np.round(B.min(0),5), np.round(B.max(0),5))

for i, ids in enumerate(sorted(loops, key=len, reverse=True)):
    ids = ordered_loop(ids)
    xyz = V[ids]
    perimeter = np.linalg.norm(
        np.diff(np.vstack([xyz, xyz[0]]), axis=0), axis=1
    ).sum()

    print(f"\nBOUNDARY LOOP {i}: {len(ids)} vertices")
    print("  perimeter mm:", round(perimeter*1000, 3))
    print("  centroid:", np.round(xyz.mean(0),5))
    print("  bounds:", np.round(xyz.min(0),5), np.round(xyz.max(0),5))
    report("  to MICA projected seam", xyz, P)
    report("  to MHR boundary", xyz, B)

    # Compare the loop's own point spacing with the MHR seam spacing.
    edges = np.linalg.norm(np.diff(np.vstack([xyz,xyz[0]]),axis=0),axis=1)
    print("  edge length mm mean/p95:",
          round(edges.mean()*1000,3),
          round(np.percentile(edges,95)*1000,3))

print("\nNo files modified.")

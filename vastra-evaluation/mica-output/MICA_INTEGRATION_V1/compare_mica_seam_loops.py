import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
d = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
s = np.load(OUT / "ordered_seam_correspondence.npz")

V = d["vertices"].astype(float)
F = d["faces"].astype(np.int64)
P = s["mica_projected_points"].astype(float)
B = s["mhr_boundary_points"].astype(float)

R = np.diag([1., -1., -1.])
t = np.array([-0.05790154864113131, -0.8944844612772209, -2.4227278223645987])
V = V @ R + t
P = P @ R + t
B = B @ R + t

counts = Counter()
for tri in F:
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        counts[tuple(sorted((int(a), int(b))))] += 1

adj = defaultdict(set)
for (a, b), n in counts.items():
    if n == 1:
        adj[a].add(b)
        adj[b].add(a)

unseen = set(adj)
loops = []
while unseen:
    start = next(iter(unseen))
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
    loops.append(comp)

def order_loop(comp):
    start = min(comp)
    ordered = [start]
    prev = None
    cur = start
    while True:
        candidates = [x for x in adj[cur] if x != prev]
        if not candidates:
            break
        nxt = candidates[0]
        if nxt == start:
            break
        if nxt in ordered:
            break
        ordered.append(nxt)
        prev, cur = cur, nxt
    return np.array(ordered, dtype=int)

print("=== BOUNDARY LOOP COMPARISON ===")
for i, comp in enumerate(sorted(loops, key=len, reverse=True)):
    ids = order_loop(comp)
    xyz = V[ids]
    dist_p, _ = cKDTree(P).query(xyz)
    dist_b, _ = cKDTree(B).query(xyz)
    perimeter = np.linalg.norm(np.diff(np.vstack([xyz, xyz[0]]), axis=0), axis=1).sum()
    print(f"\nLoop {i}: {len(ids)} vertices")
    print("  perimeter mm:", round(perimeter * 1000, 2))
    print("  centroid:", np.round(xyz.mean(axis=0), 5))
    print("  bounds:", np.round(xyz.min(axis=0), 5), np.round(xyz.max(axis=0), 5))
    print("  nearest V3 projected seam mean/p95/max mm:",
          np.round([dist_p.mean(), np.percentile(dist_p,95), dist_p.max()] * 1000, 2))
    print("  nearest MHR seam mean/p95/max mm:",
          np.round([dist_b.mean(), np.percentile(dist_b,95), dist_b.max()] * 1000, 2))

large = sorted(loops, key=len, reverse=True)[:2]
if len(large) == 2 and len(large[0]) == len(large[1]):
    a, b = [V[order_loop(x)] for x in large]
    direct = np.linalg.norm(a - b, axis=1)
    reverse = np.linalg.norm(a - b[::-1], axis=1)
    print("\n=== TWO MAIN LOOP ALIGNMENT ===")
    print("Same-order mean/max mm:", round(direct.mean()*1000,3), round(direct.max()*1000,3))
    print("Reverse-order mean/max mm:", round(reverse.mean()*1000,3), round(reverse.max()*1000,3))

print("\n=== V3 CORRESPONDENCE ===")
print("178 MHR seam points:", len(B))
print("178 MICA projected points:", len(P))
print("MICA projected seam bounds:", np.round(P.min(axis=0),5), np.round(P.max(axis=0),5))
print("MHR boundary bounds:", np.round(B.min(axis=0),5), np.round(B.max(axis=0),5))

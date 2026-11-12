import numpy as np
from collections import Counter, defaultdict
from scipy.spatial import cKDTree
from pathlib import Path

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
d = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
s = np.load(OUT / "ordered_seam_correspondence.npz")

V = d["vertices"].astype(float)
F = d["faces"].astype(np.int64)
P = s["mica_projected_points"].astype(float)
B = s["mhr_boundary_points"].astype(float)

R = np.diag([1., -1., -1.])
t = np.array([-0.05790154864113131, -0.8944844612772209, -2.4227278223645987])
V, P, B = V @ R + t, P @ R + t, B @ R + t

counts = Counter()
for tri in F:
    for a, b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
        counts[tuple(sorted((int(a),int(b))))] += 1

adj = defaultdict(set)
for (a,b), n in counts.items():
    if n == 1:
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
    loops.append(comp)

def order_loop(comp):
    start = min(comp)
    result = [start]
    prev, cur = None, start
    while True:
        nxts = [x for x in adj[cur] if x != prev]
        if not nxts:
            break
        nxt = nxts[0]
        if nxt == start:
            break
        if nxt in result:
            break
        result.append(nxt)
        prev, cur = cur, nxt
    return np.array(result, dtype=int)

loops = sorted(loops, key=len, reverse=True)
main = [order_loop(x) for x in loops if len(x) == 106]

def stats(label, a, b):
    dist, _ = cKDTree(b).query(a)
    print(label)
    print("  mean mm:", round(float(dist.mean()*1000), 3))
    print("  median mm:", round(float(np.median(dist)*1000), 3))
    print("  p95 mm:", round(float(np.percentile(dist,95)*1000), 3))
    print("  max mm:", round(float(dist.max()*1000), 3))

print("MAIN LOOP COUNT:", len(main))
for i, ids in enumerate(main):
    print(f"\nLoop {i}: {len(ids)} vertices")
    stats("Loop to V3 projected MICA seam", V[ids], P)
    stats("Loop to V3 MHR boundary", V[ids], B)

if len(main) == 2:
    A, C = V[main[0]], V[main[1]]
    stats("\nLoop 0 to loop 1", A, C)
    stats("Loop 1 to loop 0", C, A)

    # Compare point sets independent of traversal direction.
    stats("Loop 0 point set to loop 1 point set", A, C)

    # Check if the two loops are geometrically coincident.
    d01, _ = cKDTree(C).query(A)
    d10, _ = cKDTree(A).query(C)
    print("\nCOINCIDENT CUT TEST")
    print("  symmetric Hausdorff mm:",
          round(float(max(d01.max(), d10.max())*1000), 3))
    print("  mean symmetric distance mm:",
          round(float((d01.mean()+d10.mean())*500), 3))

print("\nV3 MHR boundary to MICA projected seam:")
stats("MHR boundary -> projected MICA seam", B, P)

print("\nNo files modified.")

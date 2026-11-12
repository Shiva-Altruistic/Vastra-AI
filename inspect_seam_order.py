import numpy as np
from scipy.spatial import cKDTree

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mica = np.load(f"{ROOT}/mica_head_surface_cut_candidate_v2.npz")
seam = np.load(f"{ROOT}/ordered_seam_correspondence.npz")

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

V = mica["vertices"] @ R + T
P = seam["mica_projected_points"] @ R + T

faces = mica["faces"]
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
])
u = np.sort(edges, axis=1)
_, inv, counts = np.unique(u, axis=0, return_inverse=True, return_counts=True)
be = edges[counts[inv] == 1]

graph = {}
for a, b in be:
    graph.setdefault(int(a), set()).add(int(b))
    graph.setdefault(int(b), set()).add(int(a))

remaining = set(graph)
loops = []

while remaining:
    start = min(remaining)
    loop = [start]
    prev = None
    cur = start
    while True:
        choices = graph[cur] - ({prev} if prev is not None else set())
        nxt = min(choices)
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
    loops.append(np.array(loop))
    remaining.difference_update(loop)

loops = [x for x in loops if len(x) == 106]
if len(loops) != 2:
    raise RuntimeError(f"Expected two 106-point loops, got {len(loops)}")

for k, loop in enumerate(loops):
    print(f"\nMICA loop {k}")
    for reverse in (False, True):
        ids = loop[::-1] if reverse else loop
        Q = V[ids]

        tree = cKDTree(Q)
        distances, nearest = tree.query(P)

        # Check whether nearest boundary indices progress consistently
        # around the loop as the projected seam follows the MHR boundary.
        diffs = np.diff(nearest)
        wrapped = (diffs + len(ids)//2) % len(ids) - len(ids)//2
        forward = np.count_nonzero(wrapped > 0)
        backward = np.count_nonzero(wrapped < 0)
        jumps = np.count_nonzero(np.abs(wrapped) > 5)

        print(
            f"  reverse={reverse}: "
            f"mean={distances.mean()*1000:.2f}mm, "
            f"p95={np.percentile(distances,95)*1000:.2f}mm, "
            f"max={distances.max()*1000:.2f}mm, "
            f"forward={forward}, backward={backward}, "
            f"large_jumps={jumps}"
        )

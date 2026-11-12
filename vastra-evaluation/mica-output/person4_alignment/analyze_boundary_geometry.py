import numpy as np
from pathlib import Path
from collections import defaultdict

ROOT = Path.cwd()
data = np.load(ROOT / "vastra-evaluation/vastra.npz")

vertices = data["original_vertices"]
faces = data["faces"]

mask = np.load(
    ROOT / "phase3_2/diagnostics/full_face_candidate/"
    "full_face_triangle_mask.npy"
)

remaining = faces[~mask]

edges = np.sort(np.vstack([
    remaining[:, [0, 1]],
    remaining[:, [1, 2]],
    remaining[:, [2, 0]]
]), axis=1)

unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique[counts == 1]

adj = defaultdict(set)
for a, b in boundary_edges:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

# Order the closed MHR boundary loop.
start = min(adj)
loop = [start]
previous = None
current = start

while True:
    candidates = sorted(v for v in adj[current] if v != previous)
    nxt = candidates[0]

    if nxt == start:
        break

    if nxt in loop:
        raise RuntimeError("Unexpected repeated boundary vertex")

    loop.append(nxt)
    previous, current = current, nxt

ids = np.asarray(loop, dtype=int)
points = vertices[ids]

np.save(
    ROOT / "vastra-evaluation/mica-output/person4_alignment/"
    "mhr_facial_boundary_ordered.npy",
    points
)

print("MHR boundary ordered:", len(points))
print("Perimeter (mm):",
      np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()*1000)

print("\nBoundary vertices sorted by Y:")
for i in np.argsort(points[:, 1])[::max(1, len(points)//20)]:
    print(i, points[i])

print("\nBoundary saved.")

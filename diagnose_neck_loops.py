import numpy as np
from scipy.spatial import cKDTree

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mhr = np.load("vastra-evaluation/vastra.npz")
mica = np.load(f"{ROOT}/mica_head_surface_cut_candidate_v2.npz")
seam = np.load(f"{ROOT}/ordered_seam_correspondence.npz")

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

body_vertices = mhr["vertices"].astype(float)
mica_vertices = mica["vertices"].astype(float) @ R + T

body_ids = seam["mhr_boundary_vertex_ids"]
body_points = body_vertices[body_ids]

projected = seam["mica_projected_points"] @ R + T

# Build undirected boundary loops from MICA faces.
faces = mica["faces"]
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
])
undirected = np.sort(edges, axis=1)
_, inverse, counts = np.unique(
    undirected, axis=0, return_inverse=True, return_counts=True
)
boundary_edges = edges[counts[inverse] == 1]

graph = {}
for a, b in boundary_edges:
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
        choices = graph[current] - (
            {previous} if previous is not None else set()
        )
        nxt = min(choices)
        if nxt == start:
            break
        loop.append(nxt)
        previous, current = current, nxt

    loops.append(np.array(loop, dtype=int))
    remaining.difference_update(loop)

def report(name, points, target):
    tree = cKDTree(target)
    distances, _ = tree.query(points)

    print(f"\n{name}")
    print("  Vertex count:", len(points))
    print("  Centroid:", np.round(points.mean(axis=0), 5))
    print("  Min bounds:", np.round(points.min(axis=0), 5))
    print("  Max bounds:", np.round(points.max(axis=0), 5))
    print("  Nearest target mean (mm):", round(distances.mean()*1000, 2))
    print("  Nearest target p95 (mm):", round(np.percentile(distances, 95)*1000, 2))
    print("  Nearest target max (mm):", round(distances.max()*1000, 2))

print("MHR neck boundary:")
print("  Centroid:", np.round(body_points.mean(axis=0), 5))
print("  Min bounds:", np.round(body_points.min(axis=0), 5))
print("  Max bounds:", np.round(body_points.max(axis=0), 5))

report("MICA projected seam correspondence", projected, body_points)

for i, loop in enumerate(loops):
    if len(loop) == 106:
        report(f"MICA boundary loop {i}", mica_vertices[loop], body_points)
        report(f"MICA boundary loop {i} vs projected seam", mica_vertices[loop], projected)

print("\nMICA loop sizes:", [len(x) for x in loops])

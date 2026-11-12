import numpy as np
import trimesh
from pathlib import Path
from collections import Counter, defaultdict
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

cut = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
seam = np.load(OUT / "ordered_seam_correspondence.npz")

V = cut["vertices"].astype(float)
F = cut["faces"].astype(np.int64)
index_map = cut["index_map"].astype(np.int64)
path_ids = cut["seam_path_vertex_ids"].astype(np.int64)
path_edges = cut["seam_edges"].astype(np.int64)

R = np.diag([1.0, -1.0, -1.0])
t = np.array([-0.05790154864113131, -0.8944844612772209, -2.4227278223645987])
transform = lambda x: np.asarray(x) @ R + t

print("=== CUT MESH ===")
print("Vertices/faces:", V.shape, F.shape)
print("Index map range:", index_map.min(), index_map.max())
print("Path IDs:", len(path_ids), "unique:", len(np.unique(path_ids)))
print("Path edges:", path_edges.shape)

# Count mesh boundary edges.
counts = Counter()
for tri in F:
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        counts[tuple(sorted((int(a), int(b))))] += 1

boundary_edges = [e for e, n in counts.items() if n == 1]
print("Boundary edges:", len(boundary_edges))

# Connected components of the boundary-edge graph.
adj = defaultdict(set)
for a, b in boundary_edges:
    adj[a].add(b)
    adj[b].add(a)

components = []
unseen = set(adj)
while unseen:
    start = unseen.pop()
    stack = [start]
    comp = {start}
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v in unseen:
                unseen.remove(v)
                comp.add(v)
                stack.append(v)
    components.append(comp)

print("Boundary components:", len(components))
for i, comp in enumerate(sorted(components, key=len, reverse=True)[:10]):
    degrees = [len(adj[v]) for v in comp]
    print(
        f"  component {i}: vertices={len(comp)}, "
        f"degree1={degrees.count(1)}, degree2={degrees.count(2)}, "
        f"other={sum(d not in (1,2) for d in degrees)}"
    )

# Verify whether the supplied path edges are mesh edges.
mesh_edges = set(counts)
path_edge_set = {tuple(sorted(map(int, e))) for e in path_edges}
print("Path edges present in mesh:", len(path_edge_set & mesh_edges), "/", len(path_edge_set))
print("Path vertices on boundary:", sum(v in adj for v in path_ids), "/", len(path_ids))

# Compare candidate vertices against original aligned MICA mesh.
mica_path = OUT / "mica_head_person4_aligned.obj"
mica = trimesh.load(mica_path, force="mesh", process=False)
MV = np.asarray(mica.vertices, dtype=float)

print("\n=== INDEX MAP CHECK ===")
print("Original MICA vertices:", MV.shape)
if index_map.max() < len(MV):
    mapped = MV[index_map]
    d = np.linalg.norm(V - mapped, axis=1)
    print("Candidate vs original[index_map] distance:")
    print("  mean:", float(d.mean()), "max:", float(d.max()))
else:
    print("Index map exceeds original MICA vertex range.")

# Compare path to the V3 projected seam in both coordinate frames.
projected = seam["mica_projected_points"].astype(float)
path_v = V[path_ids]
for label, a, b in [
    ("native candidate vs native projections", path_v, projected),
    ("export candidate vs export projections", transform(path_v), transform(projected)),
]:
    tree = cKDTree(a)
    dist, _ = tree.query(b)
    print(f"\n{label}:")
    print("  mean nearest distance:", float(dist.mean()))
    print("  p95:", float(np.percentile(dist, 95)))
    print("  max:", float(dist.max()))

# Check whether candidate path points form a closed ordered loop.
if len(path_edges):
    path_adj = defaultdict(set)
    for a, b in path_edges:
        path_adj[int(a)].add(int(b))
        path_adj[int(b)].add(int(a))
    degrees = [len(path_adj[v]) for v in path_adj]
    print("\n=== PATH GRAPH ===")
    print("Path graph vertices:", len(path_adj))
    print("Degree 1:", degrees.count(1))
    print("Degree 2:", degrees.count(2))
    print("Other degrees:", sum(d not in (1,2) for d in degrees))

print("\nInspection complete. No files modified.")

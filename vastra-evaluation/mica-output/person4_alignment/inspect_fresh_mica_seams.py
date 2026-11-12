import numpy as np
import trimesh
from pathlib import Path
from collections import defaultdict, deque
from scipy.spatial import cKDTree

ROOT = Path.cwd()

OUT = ROOT / "vastra-evaluation/mica-output"
ALIGN = OUT / "person4_alignment"

head = np.load(
    ALIGN / "mica_head_person4_fresh_aligned_vertices.npy"
)

mesh = trimesh.load(
    OUT / "vastra_mica_head.obj",
    force="mesh",
    process=False
)

faces = np.asarray(mesh.faces)

# Extract MICA boundary edges
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
])

edges = np.sort(edges, axis=1)
unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary = unique[counts == 1]

adj = defaultdict(set)

for a, b in boundary:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

# Connected boundary components
remaining = set(adj)
components = []

while remaining:
    start = next(iter(remaining))
    queue = deque([start])
    remaining.remove(start)
    component = []

    while queue:
        v = queue.popleft()
        component.append(v)

        for n in adj[v]:
            if n in remaining:
                remaining.remove(n)
                queue.append(n)

    components.append(np.array(component, dtype=int))

# MHR boundary
data = np.load(ROOT / "vastra-evaluation/vastra.npz")
mhr_vertices = data["original_vertices"]
mhr_faces = data["faces"]

mask = np.load(
    ROOT / "phase3_2/diagnostics/full_face_candidate/"
    "full_face_triangle_mask.npy"
)

remaining_faces = mhr_faces[~mask]

mhr_edges = np.vstack([
    remaining_faces[:, [0, 1]],
    remaining_faces[:, [1, 2]],
    remaining_faces[:, [2, 0]]
])

mhr_edges = np.sort(mhr_edges, axis=1)
mhr_unique, mhr_counts = np.unique(
    mhr_edges, axis=0, return_counts=True
)

mhr_boundary_edges = mhr_unique[mhr_counts == 1]
mhr_boundary_ids = np.unique(mhr_boundary_edges)
mhr_loop = mhr_vertices[mhr_boundary_ids]

print("=" * 60)
print("FRESH MICA NATURAL BOUNDARY ANALYSIS")
print("=" * 60)

print("MICA boundary edges:", len(boundary))
print("MICA boundary components:", len(components))
print("MHR boundary vertices:", len(mhr_loop))

tree = cKDTree(mhr_loop)

for i, ids in enumerate(components):
    points = head[ids]
    distances, _ = tree.query(points)

    print(f"\nMICA boundary component {i}")
    print("Vertices:", len(ids))
    print("Bounds min:", points.min(axis=0))
    print("Bounds max:", points.max(axis=0))
    print("Center:", points.mean(axis=0))
    print("Vertex degrees:", sorted(set(len(adj[v]) for v in ids)))
    print("Mean distance to MHR boundary (mm):",
          distances.mean() * 1000)
    print("Median distance (mm):",
          np.median(distances) * 1000)
    print("Maximum distance (mm):",
          distances.max() * 1000)

    np.save(
        ALIGN / f"fresh_mica_boundary_component_{i}.npy",
        ids
    )

print("\nMHR boundary:")
print("Bounds min:", mhr_loop.min(axis=0))
print("Bounds max:", mhr_loop.max(axis=0))
print("Center:", mhr_loop.mean(axis=0))

print("\nNo geometry was modified.")

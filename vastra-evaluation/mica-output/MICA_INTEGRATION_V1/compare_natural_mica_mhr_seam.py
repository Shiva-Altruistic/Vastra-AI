import numpy as np
from pathlib import Path
from collections import defaultdict, deque
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
REC = ROOT / "MICA_SURFACE_RECOVERY_V1"

# Original MICA mesh and ordered natural blue boundary
mica = np.load(REC / "original_mica_reconstructed.npz")
V_mica = mica["vertices"]
F_mica = mica["faces"]
blue = np.loadtxt(REC / "boundary_group_1_ordered.csv", delimiter=",", skiprows=1)

# Original MHR rest-pose mesh
mhr = np.load(ROOT / "person4_mhr_skinning.npz")
V_mhr = mhr["rest_vertices"].astype(np.float64)
F_mhr = mhr["faces"].astype(np.int64)

def boundary_groups(vertices, faces):
    edges = np.sort(np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ]), axis=1)

    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]

    adj = defaultdict(set)
    for a, b in boundary:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))

    remaining = set(adj)
    groups = []

    while remaining:
        start = min(remaining)
        queue = deque([start])
        remaining.remove(start)
        group = []

        while queue:
            u = queue.popleft()
            group.append(u)
            for v in adj[u]:
                if v in remaining:
                    remaining.remove(v)
                    queue.append(v)

        groups.append(group)

    return boundary, adj, groups

def perimeter(points):
    return np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()

def describe(name, points):
    print(f"\n{name}")
    print("  Points:", len(points))
    print("  Centroid:", np.round(points.mean(axis=0), 6))
    print("  Bounds min:", np.round(points.min(axis=0), 6))
    print("  Bounds max:", np.round(points.max(axis=0), 6))
    print("  Perimeter:", round(float(perimeter(points)), 6))

print("=== NATURAL MICA BLUE LOOP ===")
describe("MICA blue boundary", blue)

print("\n=== MHR BOUNDARY TOPOLOGY ===")
mhr_boundary_edges, mhr_adj, mhr_groups = boundary_groups(V_mhr, F_mhr)
print("MHR boundary edges:", len(mhr_boundary_edges))
print("MHR boundary vertices:", len(mhr_adj))
print("MHR connected boundary groups:", len(mhr_groups))

all_mhr_boundary_ids = []
for i, group in enumerate(mhr_groups):
    ids = np.asarray(group, dtype=int)
    points = V_mhr[ids]
    degrees = defaultdict(int)
    for v in ids:
        degrees[len(mhr_adj[v])] += 1

    print(f"\nMHR boundary group {i}")
    print("  Vertices:", len(ids))
    print("  Degree counts:", dict(sorted(degrees.items())))
    print("  Centroid:", np.round(points.mean(axis=0), 6))
    print("  Bounds min:", np.round(points.min(axis=0), 6))
    print("  Bounds max:", np.round(points.max(axis=0), 6))
    print("  Perimeter estimate:", round(float(
        sum(np.linalg.norm(V_mhr[a] - V_mhr[b]) for a, b in mhr_boundary_edges
            if a in set(ids) and b in set(ids))
    ), 6))
    all_mhr_boundary_ids.append(ids)

print("\n=== MICA BLUE LOOP TO MHR BOUNDARY DISTANCES ===")
for i, ids in enumerate(all_mhr_boundary_ids):
    target = V_mhr[ids]
    tree = cKDTree(target)
    distances, nearest = tree.query(blue, k=1)

    print(f"\nMHR boundary group {i}")
    print("  Mean nearest distance:", round(float(distances.mean()), 6))
    print("  Median nearest distance:", round(float(np.median(distances)), 6))
    print("  P95 nearest distance:", round(float(np.percentile(distances, 95)), 6))
    print("  Maximum nearest distance:", round(float(distances.max()), 6))
    print("  MICA points within 5 mm:", int(np.sum(distances <= 0.005)), "/", len(blue))
    print("  MICA points within 10 mm:", int(np.sum(distances <= 0.010)), "/", len(blue))

print("\n=== MICA BLUE LOOP TO ENTIRE MHR SURFACE VERTICES ===")
surface_tree = cKDTree(V_mhr)
distances, nearest = surface_tree.query(blue, k=1)
print("Mean:", round(float(distances.mean()), 6))
print("Median:", round(float(np.median(distances)), 6))
print("P95:", round(float(np.percentile(distances, 95)), 6))
print("Maximum:", round(float(distances.max()), 6))
print("Within 5 mm:", int(np.sum(distances <= 0.005)), "/", len(blue))
print("Within 10 mm:", int(np.sum(distances <= 0.010)), "/", len(blue))

np.savez(
    ROOT / "natural_mica_mhr_seam_diagnostic.npz",
    mica_blue_points=blue,
    mhr_boundary_edges=mhr_boundary_edges,
    mhr_boundary_group_ids=np.array(
        [np.asarray(g, dtype=np.int64) for g in mhr_groups],
        dtype=object
    ),
    nearest_mhr_surface_distances=distances,
    nearest_mhr_surface_vertex_ids=nearest
)
print("\nSaved natural_mica_mhr_seam_diagnostic.npz")

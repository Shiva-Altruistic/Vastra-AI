import json
import numpy as np
import trimesh
import pandas as pd

from pathlib import Path
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
OPT = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
OUT = OPT / "VALIDATION"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(V4) as z:
    V = z["refined_vertices"].astype(float)
    F = z["refined_faces"].astype(int)
    route = z["route_points"].astype(float)

Q = np.load(OPT / "optimized_30_targets.npy")
s = np.load(OPT / "optimized_route_positions_mm.npy") / 1000.0

if Q.shape != (30, 3):
    raise RuntimeError(f"Expected 30 targets, got {Q.shape}")

# Exact nearest point on triangle surface.
mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)

try:
    closest, distances, face_ids = trimesh.proximity.closest_point(mesh, Q)
except Exception as e:
    raise RuntimeError(
        "Exact point-to-triangle query failed. "
        "Install the required spatial-index dependency before continuing: "
        + str(e)
    )

dist_mm = distances * 1000

# Contour segment lengths and cyclic order.
seg = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1) * 1000

# Detect non-adjacent 3D segment intersections using segment-to-segment distance.
def segment_distance(p1, q1, p2, q2):
    u = q1-p1
    v = q2-p2
    w = p1-p2
    a = np.dot(u,u)
    b = np.dot(u,v)
    c = np.dot(v,v)
    d = np.dot(u,w)
    e = np.dot(v,w)
    D = a*c-b*b
    SMALL = 1e-12

    if D < SMALL:
        sc = 0.0
        tc = np.clip(e/c if c > SMALL else 0.0, 0, 1)
    else:
        sc = np.clip((b*e-c*d)/D, 0, 1)
        tc = np.clip((a*e-b*d)/D, 0, 1)

    # Recompute clamped closest points robustly.
    for _ in range(3):
        P = p1 + sc*u
        Qp = p2 + tc*v
        delta = P-Qp
        sc = np.clip(np.dot(delta, v)*(-1)/max(a, SMALL), 0, 1)
        tc = np.clip(np.dot(delta, u)/max(c, SMALL), 0, 1)

    return float(np.linalg.norm((p1+sc*u)-(p2+tc*v)))

intersection_candidates = []
N = len(Q)

for i in range(N):
    a0, a1 = Q[i], Q[(i+1)%N]
    for j in range(i+2, N):
        if (j+1)%N == i:
            continue
        b0, b1 = Q[j], Q[(j+1)%N]
        d = segment_distance(a0,a1,b0,b1)
        if d < 0.001:
            intersection_candidates.append({
                "segment_a": i,
                "segment_b": j,
                "distance_mm": d*1000
            })

# Surface mesh connectivity and route graph.
edges = np.unique(np.sort(np.vstack([
    F[:,[0,1]], F[:,[1,2]], F[:,[2,0]]
]), axis=1), axis=0)

edge_len = np.linalg.norm(V[edges[:,0]]-V[edges[:,1]], axis=1)
rows = np.r_[edges[:,0], edges[:,1]]
cols = np.r_[edges[:,1], edges[:,0]]
weights = np.r_[edge_len, edge_len]

G = coo_matrix((weights,(rows,cols)),shape=(len(V),len(V))).tocsr()

# Map exact projected targets to nearest mesh vertices.
tree = cKDTree(V)
_, target_vertices = tree.query(closest)

# Shortest mesh paths between consecutive projected targets.
pair_surface_distances = []
for i in range(N):
    a = int(target_vertices[i])
    b = int(target_vertices[(i+1)%N])
    d = dijkstra(G, directed=False, indices=a)[b]
    pair_surface_distances.append(float(d*1000))

pair_surface_distances = np.asarray(pair_surface_distances)

report = {
    "target_count": int(N),
    "surface_distance_mm": {
        "mean": float(dist_mm.mean()),
        "max": float(dist_mm.max()),
        "targets_over_0_1mm": int(np.sum(dist_mm > 0.1)),
        "targets_over_1mm": int(np.sum(dist_mm > 1.0))
    },
    "contour_segment_mm": {
        "min": float(seg.min()),
        "median": float(np.median(seg)),
        "max": float(seg.max()),
        "perimeter": float(seg.sum())
    },
    "nonadjacent_segment_intersection_candidates": intersection_candidates,
    "intersection_candidate_count": len(intersection_candidates),
    "mesh_surface_path_between_targets_mm": {
        "mean": float(pair_surface_distances.mean()),
        "max": float(pair_surface_distances.max()),
        "total": float(pair_surface_distances.sum())
    },
    "target_nearest_mesh_vertex_ids": target_vertices.tolist(),
    "target_projected_face_ids": face_ids.tolist(),
    "anatomical_seam_confirmed": False
}

(OUT/"validation_report.json").write_text(json.dumps(report, indent=2))

pd.DataFrame({
    "target_index": np.arange(N),
    "surface_distance_mm": dist_mm,
    "projected_face_id": face_ids,
    "nearest_vertex_id": target_vertices,
    "next_surface_path_mm": pair_surface_distances
}).to_csv(OUT/"target_surface_validation.csv", index=False)

print(json.dumps(report, indent=2))
print("\nSaved:", OUT)

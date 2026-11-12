from pathlib import Path
from collections import deque
import csv
import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
OUT = ALIGN / "V4_NECK_ROUTE_AUDIT_V1"
OUT.mkdir(parents=True, exist_ok=True)

MHR_PATH = ROOT / "vastra.npz"
MICA_PATH = ALIGN / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = ALIGN / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
V4_PATH = ALIGN / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

for p in (MHR_PATH, MICA_PATH, BOUNDARY_PATH, V4_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {p}")

mhr = np.load(MHR_PATH)
V = np.asarray(mhr["original_vertices"], dtype=np.float64)
F = np.asarray(mhr["faces"], dtype=np.int64)

mica = trimesh.load(MICA_PATH, force="mesh", process=False)
MV = np.asarray(mica.vertices, dtype=np.float64)
MF = np.asarray(mica.faces, dtype=np.int64)
boundary_ids = np.load(BOUNDARY_PATH).astype(np.int64)
B = MV[boundary_ids]

v4 = np.load(V4_PATH)
RV = np.asarray(v4["refined_vertices"], dtype=np.float64)
RF = np.asarray(v4["refined_faces"], dtype=np.int64)
route = np.asarray(v4["route_points"], dtype=np.float64)
anchors = np.asarray(v4["anchors"], dtype=np.float64)

if route.ndim != 2 or route.shape[1] != 3:
    raise ValueError(f"Unexpected route shape: {route.shape}")

# Refined mesh graph.
edges = np.vstack([RF[:, [0, 1]], RF[:, [1, 2]], RF[:, [2, 0]]])
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

adj = [set() for _ in range(len(RV))]
for a, b in edges:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

route_tree = cKDTree(RV)
route_vertex_dist, route_vertex_ids = route_tree.query(route, k=1)
route_vertex_ids = route_vertex_ids.astype(np.int64)

# Consecutive route points should map to the same or adjacent refined vertices.
edge_steps = []
for i in range(len(route_vertex_ids) - 1):
    a = int(route_vertex_ids[i])
    b = int(route_vertex_ids[i + 1])
    if a == b:
        edge_steps.append("same_vertex")
    elif b in adj[a]:
        edge_steps.append("mesh_edge")
    else:
        edge_steps.append("not_direct_edge")

# Route nonlocal clearance: exclude local route neighbors.
def point_segment_distance(points, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-16:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    q = a + t[:, None] * ab
    return np.linalg.norm(points - q, axis=1)

segment_count = len(route) - 1
min_nonlocal_clearance = float("inf")
near_counts = {1: 0, 2: 0, 3: 0, 5: 0}
for i in range(segment_count):
    a, b = route[i], route[i + 1]
    for j in range(i + 1, segment_count):
        cyclic_sep = min(j - i, segment_count - (j - i))
        if cyclic_sep <= 3:
            continue
        d = point_segment_distance(
            np.vstack([route[j], route[j + 1]]), a, b
        ).min()
        min_nonlocal_clearance = min(min_nonlocal_clearance, float(d))
        for threshold in near_counts:
            if d < threshold / 1000.0:
                near_counts[threshold] += 1

# Route proximity to MICA boundary (nearest point, not paired correspondence).
boundary_tree = cKDTree(B)
route_to_boundary, route_to_boundary_ids = boundary_tree.query(route, k=1)

# Route bounds and centroid relative to the MICA loop.
route_length_mm = float(
    np.linalg.norm(np.diff(route, axis=0), axis=1).sum() * 1000
)
mica_perimeter_mm = float(
    np.linalg.norm(np.roll(B, -1, axis=0) - B, axis=1).sum() * 1000
)

# Construct route vertex set and a two-ring local patch on refined MHR.
seed_vertices = set(map(int, route_vertex_ids))
patch_vertices = set(seed_vertices)
frontier = set(seed_vertices)
for _ in range(2):
    nxt = set()
    for u in frontier:
        nxt.update(adj[u])
    nxt -= patch_vertices
    patch_vertices.update(nxt)
    frontier = nxt

patch_vertices = np.asarray(sorted(patch_vertices), dtype=np.int64)
patch_set = set(map(int, patch_vertices))
mask = np.array([
    all(int(x) in patch_set for x in face) for face in RF
], dtype=bool)
patch_faces_global = RF[mask]

if len(patch_faces_global) == 0:
    raise RuntimeError("Local route patch contains no faces.")

used = np.unique(patch_faces_global)
remap = np.full(len(RV), -1, dtype=np.int64)
remap[used] = np.arange(len(used))
patch_faces = remap[patch_faces_global]
patch_mesh = trimesh.Trimesh(
    vertices=RV[used], faces=patch_faces, process=False
)

# Build scene with original body and head, local route patch and route.
scene = trimesh.Scene()

body = trimesh.Trimesh(vertices=V.copy(), faces=F.copy(), process=False)
body.visual.face_colors = [155, 170, 190, 255]
scene.add_geometry(body, node_name="Person4_MHR_original")

head = trimesh.Trimesh(vertices=MV.copy(), faces=MF.copy(), process=False)
head.visual.face_colors = [220, 170, 140, 255]
scene.add_geometry(head, node_name="MICA_head_original")

patch_mesh.visual.face_colors = [30, 190, 220, 170]
scene.add_geometry(patch_mesh, node_name="V4_two_ring_surface_patch")

# Route line, plus sparse numbered marker spheres.
scene.add_geometry(
    trimesh.load_path(route),
    node_name="V4_continuous_surface_route"
)

for i in range(0, len(route), max(1, len(route) // 30)):
    marker = trimesh.creation.icosphere(subdivisions=2, radius=0.0035)
    marker.apply_translation(route[i])
    marker.visual.vertex_colors = [245, 205, 35, 255]
    scene.add_geometry(marker, node_name=f"route_point_{i:03d}")

# MICA boundary points in orange.
for i, p in enumerate(B):
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.0028)
    marker.apply_translation(p)
    marker.visual.vertex_colors = [255, 115, 35, 255]
    scene.add_geometry(marker, node_name=f"MICA_boundary_{i:02d}")

glb_path = OUT / "v4_route_neck_region_inspection.glb"
scene.export(glb_path)

rows = []
for i, p in enumerate(route):
    rows.append({
        "route_point_index": i,
        "nearest_refined_vertex_id": int(route_vertex_ids[i]),
        "route_to_refined_vertex_error_mm": float(route_vertex_dist[i] * 1000),
        "nearest_mica_boundary_index": int(route_to_boundary_ids[i]),
        "nearest_mica_boundary_distance_mm": float(route_to_boundary[i] * 1000),
    })

with (OUT / "route_point_audit.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "min": float(x.min()),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(x.max()),
    }

report = {
    "status": "V4_ROUTE_CONNECTIVITY_AND_LOCAL_REGION_AUDITED",
    "source": {
        "mhr": str(MHR_PATH),
        "mica": str(MICA_PATH),
        "v4": str(V4_PATH),
    },
    "mesh": {
        "refined_vertices": int(len(RV)),
        "refined_faces": int(len(RF)),
        "unique_edges": int(len(edges)),
        "route_points": int(len(route)),
    },
    "route": {
        "length_mm": route_length_mm,
        "mica_boundary_perimeter_mm": mica_perimeter_mm,
        "route_to_mica_perimeter_ratio": route_length_mm / mica_perimeter_mm,
        "route_to_refined_vertex_error_mm": stats(route_vertex_dist * 1000),
        "consecutive_mapping": {
            "same_vertex": int(edge_steps.count("same_vertex")),
            "mesh_edge": int(edge_steps.count("mesh_edge")),
            "not_direct_edge": int(edge_steps.count("not_direct_edge")),
        },
        "nonlocal_clearance_min_mm": (
            float(min_nonlocal_clearance * 1000)
            if np.isfinite(min_nonlocal_clearance) else None
        ),
        "nonlocal_segment_pair_counts_below_mm": near_counts,
    },
    "route_to_mica_boundary_nearest_distance_mm": stats(
        route_to_boundary * 1000
    ),
    "local_patch": {
        "refined_vertices": int(len(used)),
        "faces": int(len(patch_faces)),
        "vertex_rings_from_route": 2,
    },
    "interpretation_limits": [
        "This tests continuity on the refined MHR mesh, not anatomical correctness.",
        "The nearest MICA boundary distance is not a paired anatomical correspondence.",
        "The V4 route remains a diagnostic candidate, not an approved cut or seam.",
        "No original mesh, topology, or skeleton was modified.",
    ],
    "outputs": {
        "glb": str(glb_path),
        "csv": str(OUT / "route_point_audit.csv"),
        "report": str(OUT / "v4_route_neck_region_report.json"),
    },
}

(OUT / "v4_route_neck_region_report.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report, indent=2))
print("\nCreated:", OUT)

import json
import numpy as np
import trimesh
from pathlib import Path
from collections import defaultdict, deque
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
cut = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
seam = np.load(OUT / "ordered_seam_correspondence.npz")

V_native = cut["vertices"].astype(np.float64)
F = cut["faces"].astype(np.int64)

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

V = V_native @ R + T
P = seam["mica_projected_points"].astype(float) @ R + T
B = seam["mhr_boundary_points"].astype(float) @ R + T

# Face adjacency through shared edges.
edge_faces = defaultdict(list)
for fi, tri in enumerate(F):
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        edge_faces[tuple(sorted((int(a), int(b))))].append(fi)

face_adj = defaultdict(set)
for fs in edge_faces.values():
    if len(fs) == 2:
        a, b = fs
        face_adj[a].add(b)
        face_adj[b].add(a)

# Connected face components.
labels = np.full(len(F), -1, dtype=np.int32)
components = []

for seed in range(len(F)):
    if labels[seed] >= 0:
        continue
    cid = len(components)
    q = deque([seed])
    labels[seed] = cid
    faces_in_component = []

    while q:
        fi = q.popleft()
        faces_in_component.append(fi)
        for nb in face_adj[fi]:
            if labels[nb] < 0:
                labels[nb] = cid
                q.append(nb)

    components.append(np.asarray(faces_in_component, dtype=np.int64))

# Vertex and boundary ownership for each component.
reports = []
for cid, face_ids in enumerate(components):
    local_faces = F[face_ids]
    vertex_ids = np.unique(local_faces)
    xyz = V[vertex_ids]

    # Surface area in export coordinates.
    tri = V[local_faces]
    area = 0.5 * np.linalg.norm(
        np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
        axis=1
    ).sum()

    tree = cKDTree(xyz)
    dp, _ = tree.query(P)
    db, _ = tree.query(B)

    # Boundary edges owned by this component.
    local_edge_count = defaultdict(int)
    for tri_ids in local_faces:
        for a, b in (
            (tri_ids[0], tri_ids[1]),
            (tri_ids[1], tri_ids[2]),
            (tri_ids[2], tri_ids[0])
        ):
            local_edge_count[tuple(sorted((int(a), int(b))))] += 1

    boundary_edges = [
        e for e, n in local_edge_count.items() if n == 1
    ]
    boundary_vertex_ids = sorted({
        v for e in boundary_edges for v in e
    })

    reports.append({
        "component_id": cid,
        "face_count": int(len(face_ids)),
        "vertex_count": int(len(vertex_ids)),
        "surface_area_m2": float(area),
        "centroid_export": xyz.mean(axis=0).tolist(),
        "bounds_min_export": xyz.min(axis=0).tolist(),
        "bounds_max_export": xyz.max(axis=0).tolist(),
        "boundary_edge_count": int(len(boundary_edges)),
        "boundary_vertex_count": int(len(boundary_vertex_ids)),
        "distance_to_v3_mica_seam_mm": {
            "mean": float(dp.mean() * 1000),
            "p95": float(np.percentile(dp, 95) * 1000),
            "max": float(dp.max() * 1000)
        },
        "distance_to_mhr_boundary_mm": {
            "mean": float(db.mean() * 1000),
            "p95": float(np.percentile(db, 95) * 1000),
            "max": float(db.max() * 1000)
        }
    })

# Export each component separately for visual/topological inspection.
component_dir = OUT / "COMPONENT_ANALYSIS_V1"
component_dir.mkdir(exist_ok=True)

for item, face_ids in zip(reports, components):
    mesh = trimesh.Trimesh(
        vertices=V.copy(),
        faces=F[face_ids].copy(),
        process=False
    )
    mesh.export(component_dir / f"mica_component_{item['component_id']}.obj")

report = {
    "stage": "V3_COMPONENT_AWARE_INTEGRATION_PREPARATION",
    "source_cut_candidate": "mica_head_surface_cut_candidate_v2.npz",
    "source_seam": "ordered_seam_correspondence.npz",
    "coordinate_frame": "SAM-3D exported",
    "component_count": len(components),
    "total_faces": int(len(F)),
    "components": reports,
    "integration_status": "NOT_STITCHED",
    "source_assets_modified": False,
    "next_operation": (
        "Select anatomically valid head components, establish the neck opening, "
        "then stitch the MICA and MHR boundaries with topology validation."
    )
}

path = component_dir / "component_integration_report.json"
path.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print("\nComponent OBJ files:", component_dir)
print("Report:", path)
print("Original assets modified: False")

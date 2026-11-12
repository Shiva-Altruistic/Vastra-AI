from pathlib import Path
import json
import csv
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
OUT = ALIGN / "ANATOMICAL_TARGET_AUDIT_V1"
OUT.mkdir(parents=True, exist_ok=True)

MHR_PATH = ROOT / "vastra.npz"
MICA_PATH = ALIGN / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = (
    ALIGN / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
)
V4_PATH = ALIGN / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

for p in (MHR_PATH, MICA_PATH, BOUNDARY_PATH, V4_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Required existing artifact not found: {p}")

mhr = np.load(MHR_PATH)
V = np.asarray(mhr["original_vertices"], dtype=np.float64)
F = np.asarray(mhr["faces"], dtype=np.int64)
J = np.asarray(mhr["pred_joint_coords"], dtype=np.float64)

mica_mesh = trimesh.load(MICA_PATH, force="mesh", process=False)
if not isinstance(mica_mesh, trimesh.Trimesh):
    raise TypeError("MICA OBJ did not load as a triangle mesh.")

MV = np.asarray(mica_mesh.vertices, dtype=np.float64)
MF = np.asarray(mica_mesh.faces, dtype=np.int64)
boundary_ids = np.load(BOUNDARY_PATH).astype(np.int64)
boundary = MV[boundary_ids]

v4 = np.load(V4_PATH)
anchors = np.asarray(v4["anchors"], dtype=np.float64)
route = np.asarray(v4["route_points"], dtype=np.float64)

if len(boundary) != 30 or len(anchors) != 30:
    raise ValueError(
        f"Expected 30 paired boundary points; got {len(boundary)} and {len(anchors)}"
    )

# Nearest MHR vertices provide a stable, dependency-light local surface diagnostic.
tree = cKDTree(V)
nearest_dist, nearest_ids = tree.query(anchors, k=1)

mhr_mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
mica_normals = np.asarray(mica_mesh.vertex_normals)
mhr_normals = np.asarray(mhr_mesh.vertex_normals)

normal_dots = np.einsum(
    "ij,ij->i", mica_normals[boundary_ids], mhr_normals[nearest_ids]
)

paired_delta = anchors - boundary
paired_dist_mm = np.linalg.norm(paired_delta, axis=1) * 1000.0

# Joint coordinates are retained as anonymous indices; no anatomical labels
# are inferred from undocumented joint ordering.
joint_tree = cKDTree(J)
joint_dist, joint_ids = joint_tree.query(boundary, k=1)

def stats(x):
    return {
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }

rows = []
for i in range(30):
    rows.append({
        "boundary_order": i,
        "mica_vertex_id": int(boundary_ids[i]),
        "paired_target_distance_mm": float(paired_dist_mm[i]),
        "delta_x_mm": float(paired_delta[i, 0] * 1000),
        "delta_y_mm": float(paired_delta[i, 1] * 1000),
        "delta_z_mm": float(paired_delta[i, 2] * 1000),
        "nearest_mhr_vertex_id": int(nearest_ids[i]),
        "nearest_mhr_vertex_distance_mm": float(nearest_dist[i] * 1000),
        "signed_normal_dot": float(normal_dots[i]),
        "nearest_joint_index_unlabeled": int(joint_ids[i]),
        "nearest_joint_distance_mm": float(joint_dist[i] * 1000),
    })

with (OUT / "boundary_correspondence.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Diagnostic GLB: original body and head are preserved as separate objects.
scene = trimesh.Scene()

body = trimesh.Trimesh(vertices=V.copy(), faces=F.copy(), process=False)
body.visual.face_colors = [170, 180, 195, 255]
scene.add_geometry(body, node_name="Person4_MHR_original")

head = trimesh.Trimesh(vertices=MV.copy(), faces=MF.copy(), process=False)
head.visual.face_colors = [210, 165, 135, 255]
scene.add_geometry(head, node_name="MICA_head_aligned_original")

# V4 projected targets: cyan; MICA boundary: orange.
for i, (a, b) in enumerate(zip(boundary, anchors)):
    s1 = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
    s1.apply_translation(a)
    s1.visual.vertex_colors = [255, 125, 35, 255]
    scene.add_geometry(s1, node_name=f"MICA_boundary_{i:02d}")

    s2 = trimesh.creation.icosphere(subdivisions=2, radius=0.0035)
    s2.apply_translation(b)
    s2.visual.vertex_colors = [30, 220, 235, 255]
    scene.add_geometry(s2, node_name=f"MHR_target_{i:02d}")

    vec = b - a
    length = float(np.linalg.norm(vec))
    if length > 1e-8:
        connector = trimesh.creation.cylinder(
            radius=0.0008, height=length, sections=6
        )
        connector.apply_transform(
            trimesh.geometry.align_vectors([0, 0, 1], vec / length)
        )
        connector.apply_translation((a + b) / 2)
        connector.visual.face_colors = [245, 205, 45, 255]
        scene.add_geometry(connector, node_name=f"displacement_{i:02d}")

# Anonymous joint markers, not anatomical labels.
for i, p in enumerate(J):
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.005)
    marker.apply_translation(p)
    marker.visual.vertex_colors = [120, 235, 110, 255]
    scene.add_geometry(marker, node_name=f"joint_index_{i:03d}")

# V4 route is included as a thin diagnostic line only.
if len(route) >= 2:
    path = trimesh.load_path(route)
    scene.add_geometry(path, node_name="V4_surface_route_diagnostic")

glb_path = OUT / "person4_mica_mhr_anatomical_target_audit.glb"
scene.export(glb_path)

report = {
    "status": "ANATOMICAL_TARGET_INSPECTION_PACKAGE_CREATED",
    "purpose": "Inspection only; no geometry, topology, or skeleton was modified.",
    "sources": {
        "mhr": str(MHR_PATH),
        "mica": str(MICA_PATH),
        "boundary_indices": str(BOUNDARY_PATH),
        "v4_correspondence": str(V4_PATH),
    },
    "counts": {
        "mhr_vertices": int(len(V)),
        "mhr_faces": int(len(F)),
        "mica_vertices": int(len(MV)),
        "mica_faces": int(len(MF)),
        "boundary_points": int(len(boundary)),
        "joint_coordinates": int(len(J)),
        "v4_route_points": int(len(route)),
    },
    "paired_boundary_displacement_mm": stats(paired_dist_mm),
    "nearest_mhr_vertex_distance_mm": stats(nearest_dist * 1000.0),
    "signed_normal_dot": stats(normal_dots),
    "nearest_unlabeled_joint_distance_mm": stats(joint_dist * 1000.0),
    "normal_dot_interpretation": (
        "Near +1 means similarly oriented; near -1 means opposite orientation. "
        "Vertex-normal comparison is approximate and is not proof of anatomical pairing."
    ),
    "limitations": [
        "The 30 target points are existing V4 projected correspondences, not a proven anatomical neck seam.",
        "Nearest joint indices are intentionally unlabeled.",
        "Nearest-vertex distances and vertex normals are local diagnostics, not exact point-to-triangle measurements.",
        "Visual inspection is required before any deformation or mesh joining.",
    ],
    "outputs": {
        "glb": str(glb_path),
        "csv": str(OUT / "boundary_correspondence.csv"),
        "report": str(OUT / "anatomical_target_audit_report.json"),
    },
}
(OUT / "anatomical_target_audit_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nCreated inspection package:", OUT)

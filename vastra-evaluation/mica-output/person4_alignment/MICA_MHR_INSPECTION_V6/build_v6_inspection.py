from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_INSPECTION_V6"
OUT.mkdir(parents=True, exist_ok=True)

BODY_FILE = Path("vastra-evaluation/vastra.npz")
MICA_FILE = ROOT / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_FILE = ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
V4_FILE = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

for p in [BODY_FILE, MICA_FILE, BOUNDARY_FILE, V4_FILE]:
    if not p.exists():
        raise FileNotFoundError(p)

# ---------------------------------------------------------
# 1. Load original Person 4 body and MICA head
# ---------------------------------------------------------
body_data = np.load(BODY_FILE, allow_pickle=True)
body_vertices = body_data["original_vertices"].astype(np.float64)
body_faces = body_data["faces"].astype(np.int64)

body = trimesh.Trimesh(
    vertices=body_vertices,
    faces=body_faces,
    process=False
)

mica = trimesh.load(MICA_FILE, force="mesh", process=False)
if not isinstance(mica, trimesh.Trimesh):
    raise TypeError("MICA OBJ did not load as a triangular mesh.")

mica_vertices = np.asarray(mica.vertices, dtype=np.float64)
mica_faces = np.asarray(mica.faces, dtype=np.int64)

boundary_indices = np.load(BOUNDARY_FILE).astype(np.int64)
if boundary_indices.ndim != 1:
    raise ValueError("Unexpected MICA boundary index array.")
if np.any(boundary_indices < 0) or np.any(boundary_indices >= len(mica_vertices)):
    raise ValueError("MICA boundary indices exceed the MICA mesh.")

mica_boundary = mica_vertices[boundary_indices]

v4 = np.load(V4_FILE)
route = v4["route_points"].astype(np.float64)
mhr_anchors = v4["anchors"].astype(np.float64)

# ---------------------------------------------------------
# 2. Surface distance: MICA boundary -> original MHR surface
# ---------------------------------------------------------
print("Computing MICA boundary to original MHR surface distances...")

try:
    closest, distances, face_ids = trimesh.proximity.closest_point(
        body, mica_boundary
    )
except Exception as exc:
    print("Accelerated proximity unavailable:", repr(exc))
    print("Using exact triangle proximity fallback...")
    closest, distances, face_ids = trimesh.proximity.closest_point_naive(
        body, mica_boundary
    )

distances_mm = distances * 1000
closest_face_normals = body.face_normals[face_ids]

# Average normals of faces incident to each MICA boundary vertex.
incident = [[] for _ in range(len(mica_vertices))]
for face_id, face in enumerate(mica_faces):
    for vertex_id in face:
        incident[int(vertex_id)].append(face_id)

mica_boundary_normals = []
for vertex_id in boundary_indices:
    face_ids_local = incident[int(vertex_id)]
    if not face_ids_local:
        mica_boundary_normals.append([0.0, 0.0, 0.0])
        continue

    normal = mica.face_normals[face_ids_local].mean(axis=0)
    norm = np.linalg.norm(normal)
    mica_boundary_normals.append(normal / norm if norm > 1e-12 else [0,0,0])

mica_boundary_normals = np.asarray(mica_boundary_normals)
normal_dots = np.sum(
    mica_boundary_normals * closest_face_normals, axis=1
)

# ---------------------------------------------------------
# 3. Validate V4 projected anchors against original MHR
# ---------------------------------------------------------
print("Checking V4 anchors against original MHR surface...")

try:
    anchor_closest, anchor_distances, anchor_face_ids = (
        trimesh.proximity.closest_point(body, mhr_anchors)
    )
except Exception:
    anchor_closest, anchor_distances, anchor_face_ids = (
        trimesh.proximity.closest_point_naive(body, mhr_anchors)
    )

anchor_distances_mm = anchor_distances * 1000

# ---------------------------------------------------------
# 4. Extract a local MHR surface patch around the V4 route
# ---------------------------------------------------------
# This is a diagnostic subset only. It does not cut or modify
# the original MHR body mesh.
print("Extracting local MHR inspection patch...")

route_tree = cKDTree(route)
vertex_route_distances, _ = route_tree.query(body_vertices, k=1)

PATCH_RADIUS_MM = 45.0
selected_vertices = vertex_route_distances <= PATCH_RADIUS_MM / 1000
selected_faces_mask = np.any(selected_vertices[body_faces], axis=1)
selected_faces = body_faces[selected_faces_mask]

if len(selected_faces) == 0:
    raise RuntimeError("No MHR faces selected for local inspection patch.")

used_vertices, inverse = np.unique(selected_faces.ravel(), return_inverse=True)
patch_vertices = body_vertices[used_vertices]
patch_faces = inverse.reshape(-1, 3)

patch = trimesh.Trimesh(
    vertices=patch_vertices,
    faces=patch_faces,
    process=False
)

# ---------------------------------------------------------
# 5. Export independent diagnostic components
# ---------------------------------------------------------
mica_display = mica.copy()
mica_display.visual.face_colors = [55, 175, 245, 210]

patch.visual.face_colors = [175, 190, 210, 170]

scene = trimesh.Scene()
scene.add_geometry(patch, node_name="PERSON4_LOCAL_MHR_NECK_PATCH")
scene.add_geometry(mica_display, node_name="MICA_ALIGNED_HEAD")

# Route as orange line cylinders.
for i, (a, b) in enumerate(zip(route[:-1], route[1:])):
    vec = b - a
    length = np.linalg.norm(vec)
    if length < 1e-9:
        continue

    cylinder = trimesh.creation.cylinder(
        radius=0.0014,
        height=length,
        sections=8
    )
    transform = trimesh.geometry.align_vectors([0,0,1], vec / length)
    transform[:3,3] = (a+b)/2
    cylinder.apply_transform(transform)
    cylinder.visual.face_colors = [255, 70, 30, 255]
    scene.add_geometry(cylinder, node_name=f"V4_ROUTE_{i:03d}")

# Green MHR projected anchor markers.
for i, point in enumerate(mhr_anchors):
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.0025)
    marker.apply_translation(point)
    marker.visual.face_colors = [40, 255, 90, 255]
    scene.add_geometry(marker, node_name=f"MHR_ANCHOR_{i:02d}")

scene.export(OUT / "person4_mica_neck_inspection_v6.glb")

# Also export the patch and MICA head separately.
patch.export(OUT / "person4_local_neck_patch_v6.obj")
mica.export(OUT / "mica_head_unchanged_v6.obj")

# ---------------------------------------------------------
# 6. Report metrics
# ---------------------------------------------------------
def stats(values):
    return {
        "min": float(np.min(values)),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values))
    }

report = {
    "version": "V6_MICA_MHR_LOCAL_JUNCTION_INSPECTION",
    "status": "MEASURED_REQUIRES_REVIEW",
    "coordinate_system": "Person 4 native MHR coordinates",
    "mica_boundary": {
        "vertex_count": int(len(mica_boundary)),
        "distance_to_original_mhr_mm": stats(distances_mm),
        "normal_dot_signed": stats(normal_dots),
        "normal_dot_absolute": stats(np.abs(normal_dots)),
        "closest_mhr_face_ids": face_ids.tolist()
    },
    "v4_projected_anchors": {
        "count": int(len(mhr_anchors)),
        "distance_to_original_mhr_mm": stats(anchor_distances_mm),
        "closest_mhr_face_ids": anchor_face_ids.tolist()
    },
    "local_mhr_patch": {
        "radius_from_route_mm": PATCH_RADIUS_MM,
        "vertices": int(len(patch_vertices)),
        "faces": int(len(patch_faces))
    },
    "preservation": {
        "original_person4_body_modified": False,
        "original_mica_head_modified": False,
        "skeleton_modified": False,
        "mesh_cutting": False,
        "welding": False
    },
    "interpretation_limits": [
        "Nearest surface distance does not prove anatomical compatibility.",
        "Normal comparison is local surface orientation evidence, not a seam test.",
        "The local patch is a visualization subset, not a replacement body mesh.",
        "No head or neck geometry was deleted."
    ]
}

with open(OUT / "v6_junction_measurement_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n========== V6 RESULT ==========")
print("MICA boundary vertices:", len(mica_boundary))
print("\nMICA boundary -> original MHR distance (mm):")
for k, v in stats(distances_mm).items():
    print(f"  {k}: {v:.4f}")

print("\nMICA/MHR normal dot product:")
for k, v in stats(normal_dots).items():
    print(f"  {k}: {v:.5f}")

print("\nV4 anchors -> original MHR distance (mm):")
for k, v in stats(anchor_distances_mm).items():
    print(f"  {k}: {v:.6f}")

print("\nLocal MHR patch:", len(patch_vertices), "vertices,", len(patch_faces), "faces")
print("\nGLB:", OUT / "person4_mica_neck_inspection_v6.glb")
print("Report:", OUT / "v6_junction_measurement_report.json")
print("\nNo original geometry or skeleton was modified.")

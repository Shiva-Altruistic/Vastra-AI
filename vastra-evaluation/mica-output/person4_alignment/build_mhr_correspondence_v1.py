import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

BASE = Path("vastra-evaluation/mica-output")
ALIGN = BASE / "person4_alignment"
RECOVERY = ALIGN / "BOUNDARY_RECOVERY_V1"
OUT = ALIGN / "MHR_CORRESPONDENCE_V1"
OUT.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load Person 4 MHR geometry and verified MICA boundary.
# ------------------------------------------------------------
data = np.load("vastra-evaluation/vastra.npz")
mhr_vertices = np.asarray(data["original_vertices"], dtype=np.float64)
mhr_faces = np.asarray(data["faces"], dtype=np.int64)

mica_vertices = np.load(
    ALIGN / "mica_head_person4_fresh_aligned_vertices.npy"
).astype(np.float64)

mica_faces_mesh = trimesh.load(
    ALIGN / "mica_head_person4_fresh_aligned.obj",
    force="mesh",
    process=False
)
mica_faces = np.asarray(mica_faces_mesh.faces, dtype=np.int64)

boundary_indices = np.load(
    RECOVERY / "mica_lower_boundary_ordered_indices.npy"
).astype(np.int64)

boundary = np.load(
    RECOVERY / "mica_lower_boundary_ordered_vertices.npy"
).astype(np.float64)

if len(boundary) != 30:
    raise RuntimeError(f"Expected 30 boundary points, got {len(boundary)}")

if not np.allclose(mica_vertices[boundary_indices], boundary, atol=1e-7):
    raise RuntimeError("Canonical boundary indices and coordinates disagree.")

if not np.allclose(mica_faces_mesh.vertices, mica_vertices, atol=1e-6):
    raise RuntimeError("MICA OBJ and aligned vertex array do not match.")

mhr_mesh = trimesh.Trimesh(
    vertices=mhr_vertices,
    faces=mhr_faces,
    process=False
)

mica_mesh = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=mica_faces,
    process=False
)

# ------------------------------------------------------------
# 2. Exact closest point on the MHR triangle surface.
#    Naive method avoids an rtree dependency.
# ------------------------------------------------------------
print("Computing exact closest points on MHR triangles...")

closest_points, distances, triangle_ids = (
    trimesh.proximity.closest_point_naive(mhr_mesh, boundary)
)

distances = np.asarray(distances, dtype=np.float64)
triangle_ids = np.asarray(triangle_ids, dtype=np.int64)
closest_points = np.asarray(closest_points, dtype=np.float64)

if len(closest_points) != len(boundary):
    raise RuntimeError("Closest-point query returned an unexpected point count.")

# ------------------------------------------------------------
# 3. Build MHR triangle adjacency.
# ------------------------------------------------------------
print("Building MHR triangle adjacency...")

edge_to_faces = {}

for face_id, face in enumerate(mhr_faces):
    for a, b in (
        (face[0], face[1]),
        (face[1], face[2]),
        (face[2], face[0])
    ):
        edge = tuple(sorted((int(a), int(b))))
        edge_to_faces.setdefault(edge, []).append(face_id)

adjacent_face_pairs = set()

for linked_faces in edge_to_faces.values():
    if len(linked_faces) == 2:
        a, b = sorted(linked_faces)
        adjacent_face_pairs.add((a, b))

face_normals = np.asarray(mhr_mesh.face_normals)
mica_vertex_normals = np.asarray(mica_mesh.vertex_normals)

consecutive_adjacency = []
face_center_distances = []

for i in range(len(triangle_ids)):
    j = (i + 1) % len(triangle_ids)
    a, b = int(triangle_ids[i]), int(triangle_ids[j])

    pair = tuple(sorted((a, b)))
    consecutive_adjacency.append(
        a == b or pair in adjacent_face_pairs
    )

    centers = mhr_vertices[mhr_faces[[a, b]]].mean(axis=1)
    face_center_distances.append(
        float(np.linalg.norm(centers[0] - centers[1]))
    )

consecutive_adjacency = np.asarray(consecutive_adjacency, dtype=bool)
face_center_distances = np.asarray(face_center_distances)

# ------------------------------------------------------------
# 4. Surface-normal comparisons.
# ------------------------------------------------------------
signed_normal_dots = []
absolute_normal_dots = []

for i, face_id in enumerate(triangle_ids):
    mica_normal = mica_vertex_normals[boundary_indices[i]]
    mhr_normal = face_normals[face_id]

    mica_len = np.linalg.norm(mica_normal)
    mhr_len = np.linalg.norm(mhr_normal)

    if mica_len < 1e-10 or mhr_len < 1e-10:
        signed_normal_dots.append(float("nan"))
        absolute_normal_dots.append(float("nan"))
        continue

    dot = float(np.dot(
        mica_normal / mica_len,
        mhr_normal / mhr_len
    ))

    signed_normal_dots.append(dot)
    absolute_normal_dots.append(abs(dot))

signed_normal_dots = np.asarray(signed_normal_dots)
absolute_normal_dots = np.asarray(absolute_normal_dots)

# ------------------------------------------------------------
# 5. MICA boundary perimeter and correspondence metrics.
# ------------------------------------------------------------
mica_perimeter = float(
    np.linalg.norm(
        np.roll(boundary, -1, axis=0) - boundary,
        axis=1
    ).sum()
)

mhr_path_length = float(
    np.linalg.norm(
        np.roll(closest_points, -1, axis=0) - closest_points,
        axis=1
    ).sum()
)

unique_triangles = int(len(np.unique(triangle_ids)))

report = {
    "status": "SURFACE_CORRESPONDENCE_DIAGNOSTIC",
    "source": {
        "body": "Person 4 MHR original_vertices and faces",
        "head": "Fresh aligned MICA head",
        "boundary": "BOUNDARY_RECOVERY_V1 canonical ordered loop"
    },
    "counts": {
        "mhr_vertices": int(len(mhr_vertices)),
        "mhr_faces": int(len(mhr_faces)),
        "mica_vertices": int(len(mica_vertices)),
        "mica_faces": int(len(mica_faces)),
        "mica_boundary_points": int(len(boundary)),
        "unique_corresponding_mhr_triangles": unique_triangles
    },
    "mica_boundary_perimeter_mm": mica_perimeter * 1000,
    "mhr_closest_point_distances_mm": {
        "mean": float(np.mean(distances) * 1000),
        "median": float(np.median(distances) * 1000),
        "p95": float(np.percentile(distances, 95) * 1000),
        "max": float(np.max(distances) * 1000),
        "min": float(np.min(distances) * 1000)
    },
    "consecutive_correspondence_triangle_adjacency": {
        "adjacent_or_same_pairs": int(consecutive_adjacency.sum()),
        "total_pairs": int(len(consecutive_adjacency)),
        "ratio": float(consecutive_adjacency.mean())
    },
    "consecutive_mhr_triangle_center_distance_mm": {
        "mean": float(face_center_distances.mean() * 1000),
        "median": float(np.median(face_center_distances) * 1000),
        "max": float(face_center_distances.max() * 1000)
    },
    "normal_comparison": {
        "signed_dot_mean": float(np.nanmean(signed_normal_dots)),
        "absolute_dot_mean": float(np.nanmean(absolute_normal_dots)),
        "signed_dot_values": signed_normal_dots.tolist()
    },
    "mhr_correspondence_bounds": {
        "min": closest_points.min(axis=0).tolist(),
        "max": closest_points.max(axis=0).tolist(),
        "centroid": closest_points.mean(axis=0).tolist()
    },
    "mhr_triangle_ids": triangle_ids.tolist(),
    "warning": (
        "Closest-point correspondence is diagnostic only. "
        "It is not a cutting boundary or a continuous seam."
    )
}

# ------------------------------------------------------------
# 6. Save machine-readable correspondence.
# ------------------------------------------------------------
np.savez_compressed(
    OUT / "mhr_surface_correspondence.npz",
    mica_boundary_indices=boundary_indices,
    mica_boundary_vertices=boundary,
    mhr_closest_points=closest_points,
    mhr_closest_triangle_ids=triangle_ids,
    distances=distances,
    consecutive_triangle_adjacency=consecutive_adjacency
)

with open(OUT / "correspondence_report.json", "w") as f:
    json.dump(report, f, indent=2)

# ------------------------------------------------------------
# 7. Export diagnostic GLB.
#    Orange lines connect MICA boundary points to MHR surface.
#    Green line is the ordered MICA boundary.
# ------------------------------------------------------------
scene = trimesh.Scene()

body = mhr_mesh.copy()
body.visual.face_colors = [195, 199, 207, 255]
scene.add_geometry(body, node_name="Person4_MHR_body")

head = mica_mesh.copy()
head.visual.face_colors = [230, 230, 238, 180]
scene.add_geometry(head, node_name="Person4_MICA_head_reference")

boundary_path = trimesh.load_path([
    boundary[[i, (i + 1) % len(boundary)]]
    for i in range(len(boundary))
])
scene.add_geometry(boundary_path, node_name="Verified_MICA_boundary")

correspondence_segments = [
    np.vstack((boundary[i], closest_points[i]))
    for i in range(len(boundary))
]
correspondence_path = trimesh.load_path(correspondence_segments)
scene.add_geometry(
    correspondence_path,
    node_name="MICA_to_MHR_correspondence"
)

# Small orange spheres mark exact MHR closest points.
markers = []
for point in closest_points:
    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.0025)
    marker.apply_translation(point)
    marker.visual.face_colors = [255, 100, 20, 255]
    markers.append(marker)

if markers:
    scene.add_geometry(
        trimesh.util.concatenate(markers),
        node_name="MHR_closest_point_markers"
    )

scene.export(OUT / "mhr_surface_correspondence_diagnostic.glb")

print(json.dumps(report, indent=2))
print("\nCreated:")
print(OUT / "mhr_surface_correspondence.npz")
print(OUT / "correspondence_report.json")
print(OUT / "mhr_surface_correspondence_diagnostic.glb")

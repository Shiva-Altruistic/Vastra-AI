from pathlib import Path
import csv
import json
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_BOUNDARY_V7"
OUT.mkdir(parents=True, exist_ok=True)

body_data = np.load("vastra-evaluation/vastra.npz", allow_pickle=True)
body = trimesh.Trimesh(
    vertices=body_data["original_vertices"].astype(float),
    faces=body_data["faces"].astype(int),
    process=False
)

mica = trimesh.load(
    ROOT / "mica_head_person4_fresh_aligned.obj",
    force="mesh",
    process=False
)

boundary_ids = np.load(
    ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
).astype(int)

v4 = np.load(ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz")
route = v4["route_points"].astype(float)

mica_vertices = np.asarray(mica.vertices)
boundary = mica_vertices[boundary_ids]

print("Projecting each MICA boundary vertex onto original MHR surface...")
closest, distances, face_ids = trimesh.proximity.closest_point(
    body, boundary
)

dist_mm = distances * 1000
displacement = closest - boundary

# Surface-normal comparison.
mica_normals = []
for vertex_id in boundary_ids:
    adjacent = np.where(np.any(mica.faces == vertex_id, axis=1))[0]
    normal = mica.face_normals[adjacent].mean(axis=0)
    normal /= max(np.linalg.norm(normal), 1e-12)
    mica_normals.append(normal)

mica_normals = np.asarray(mica_normals)
mhr_normals = body.face_normals[face_ids]
normal_dot = np.sum(mica_normals * mhr_normals, axis=1)

# Assign displacement classes.
def category(d):
    if d <= 5:
        return "GOOD"
    if d <= 15:
        return "MODERATE"
    return "LARGE"

rows = []
for i in range(len(boundary)):
    rows.append({
        "boundary_order": i,
        "mica_vertex_id": int(boundary_ids[i]),
        "mhr_closest_face_id": int(face_ids[i]),
        "distance_mm": float(dist_mm[i]),
        "dx_mm": float(displacement[i, 0] * 1000),
        "dy_mm": float(displacement[i, 1] * 1000),
        "dz_mm": float(displacement[i, 2] * 1000),
        "normal_dot": float(normal_dot[i]),
        "classification": category(dist_mm[i])
    })

with open(OUT / "boundary_displacement_v7.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Build visualization.
scene = trimesh.Scene()

body_patch = trimesh.Trimesh(
    vertices=body.vertices.copy(),
    faces=body.faces.copy(),
    process=False
)
body_patch.visual.face_colors = [160, 175, 195, 65]
scene.add_geometry(body_patch, node_name="PERSON4_MHR_REFERENCE")

mica_display = mica.copy()
mica_display.visual.face_colors = [55, 175, 245, 150]
scene.add_geometry(mica_display, node_name="MICA_HEAD")

# Orange V4 boundary route.
for i, (a, b) in enumerate(zip(route[:-1], route[1:])):
    vec = b - a
    length = np.linalg.norm(vec)
    if length < 1e-9:
        continue
    cylinder = trimesh.creation.cylinder(
        radius=0.0011, height=length, sections=6
    )
    transform = trimesh.geometry.align_vectors([0, 0, 1], vec / length)
    transform[:3, 3] = (a + b) / 2
    cylinder.apply_transform(transform)
    cylinder.visual.face_colors = [255, 125, 30, 255]
    scene.add_geometry(cylinder, node_name=f"V4_ROUTE_{i:03d}")

# Displacement vectors and projected MHR points.
for i, (a, b, d) in enumerate(zip(boundary, closest, dist_mm)):
    if d <= 5:
        color = [40, 220, 90, 255]
    elif d <= 15:
        color = [255, 200, 30, 255]
    else:
        color = [245, 55, 55, 255]

    vec = b - a
    length = np.linalg.norm(vec)
    if length > 1e-9:
        line = trimesh.creation.cylinder(
            radius=0.00065, height=length, sections=6
        )
        transform = trimesh.geometry.align_vectors(
            [0, 0, 1], vec / length
        )
        transform[:3, 3] = (a + b) / 2
        line.apply_transform(transform)
        line.visual.face_colors = color
        scene.add_geometry(line, node_name=f"DISPLACEMENT_{i:02d}")

    marker = trimesh.creation.icosphere(subdivisions=1, radius=0.0018)
    marker.apply_translation(b)
    marker.visual.face_colors = color
    scene.add_geometry(marker, node_name=f"MHR_PROJECTION_{i:02d}")

scene.export(OUT / "mica_mhr_boundary_displacement_v7.glb")

# Report.
report = {
    "version": "V7_BOUNDARY_DISPLACEMENT_ANALYSIS",
    "boundary_vertices": len(boundary),
    "distance_mm": {
        "min": float(np.min(dist_mm)),
        "mean": float(np.mean(dist_mm)),
        "median": float(np.median(dist_mm)),
        "p95": float(np.percentile(dist_mm, 95)),
        "max": float(np.max(dist_mm))
    },
    "classification_counts": {
        "good_le_5mm": int(np.sum(dist_mm <= 5)),
        "moderate_5_to_15mm": int(np.sum((dist_mm > 5) & (dist_mm <= 15))),
        "large_gt_15mm": int(np.sum(dist_mm > 15))
    },
    "normal_dot": {
        "mean": float(np.mean(normal_dot)),
        "min": float(np.min(normal_dot)),
        "max": float(np.max(normal_dot))
    },
    "largest_displacements": sorted(
        rows, key=lambda x: x["distance_mm"], reverse=True
    )[:10],
    "preservation": {
        "source_meshes_modified": False,
        "skeleton_modified": False,
        "mesh_cutting": False,
        "welding": False
    }
}

(OUT / "boundary_displacement_v7_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== V7 RESULT ==========")
print("Minimum distance:", round(dist_mm.min(), 3), "mm")
print("Mean distance:", round(dist_mm.mean(), 3), "mm")
print("Median distance:", round(np.median(dist_mm), 3), "mm")
print("P95 distance:", round(np.percentile(dist_mm, 95), 3), "mm")
print("Maximum distance:", round(dist_mm.max(), 3), "mm")
print("\nGOOD (<=5mm):", int(np.sum(dist_mm <= 5)))
print("MODERATE (5-15mm):", int(np.sum((dist_mm > 5) & (dist_mm <= 15))))
print("LARGE (>15mm):", int(np.sum(dist_mm > 15)))
print("\nVisualization:", OUT / "mica_mhr_boundary_displacement_v7.glb")
print("CSV:", OUT / "boundary_displacement_v7.csv")
print("Report:", OUT / "boundary_displacement_v7_report.json")
print("No original geometry was modified.")

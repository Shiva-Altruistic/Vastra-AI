import json
import numpy as np
import trimesh
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

report = json.loads(
    (OUT / "mica_to_mhr_surface_distance_report.json").read_text()
)

mica_points = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_faces = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
).faces

records = report["per_point"]

mica_ids = np.array([
    item["mica_vertex_id"] for item in records
])

source = mica_points[mica_ids]

projected = np.array([
    item["nearest_mhr_point"] for item in records
])

distances = np.array([
    item["surface_distance_mm"] for item in records
])

normals_alignment = np.array([
    item["normal_alignment"] for item in records
])

# Ordered curve statistics
source_edges = np.linalg.norm(
    np.roll(source, -1, axis=0) - source, axis=1
)

projected_edges = np.linalg.norm(
    np.roll(projected, -1, axis=0) - projected, axis=1
)

projected_center = projected.mean(axis=0)
source_center = source.mean(axis=0)

print("\n--- PROJECTED BOUNDARY ANALYSIS ---")
print("Projected points:", len(projected))
print("Source perimeter (mm):", source_edges.sum() * 1000)
print("Projected perimeter (mm):", projected_edges.sum() * 1000)
print("Projected centroid:", projected_center)
print("Source centroid:", source_center)
print("Centroid displacement (mm):",
      np.linalg.norm(projected_center - source_center) * 1000)

print("\nProjected segment lengths (mm):")
print(np.round(projected_edges * 1000, 2))

print("\nProjection distance per point (mm):")
print(np.round(distances, 2))

print("\nNormal alignment statistics:")
print("Mean:", round(float(normals_alignment.mean()), 4))
print("Min:", round(float(normals_alignment.min()), 4))
print("Max:", round(float(normals_alignment.max()), 4))

# Check whether the projected points occupy a compact spatial region.
print("\nProjected bounds:")
print("Min:", projected.min(axis=0))
print("Max:", projected.max(axis=0))

# Export projected curve and connectors without changing source meshes.
scene = trimesh.Scene()

mhr_data = np.load(ROOT / "vastra-evaluation/vastra.npz")
body = trimesh.Trimesh(
    vertices=mhr_data["original_vertices"],
    faces=mhr_data["faces"],
    process=False
)
body.visual.face_colors = [165, 165, 175, 150]
scene.add_geometry(body, node_name="Original_MHR")

mica = trimesh.Trimesh(
    vertices=mica_points,
    faces=mica_faces,
    process=False
)
mica.visual.face_colors = [215, 215, 225, 180]
scene.add_geometry(mica, node_name="Aligned_MICA")

def add_curve(name, points, color):
    curve = trimesh.load_path(
        np.stack([points, np.roll(points, -1, axis=0)], axis=1)
    )
    curve.colors = np.tile(
        color, (len(curve.entities), 1)
    )
    scene.add_geometry(curve, node_name=name)

add_curve("MICA_boundary_GREEN", source, [30, 230, 90, 255])
add_curve("Projected_MHR_boundary_RED", projected, [255, 50, 50, 255])

connectors = trimesh.load_path(
    np.stack([source, projected], axis=1)
)
connectors.colors = np.tile(
    [255, 200, 20, 255],
    (len(connectors.entities), 1)
)
scene.add_geometry(connectors, node_name="Projection_connectors")

output = OUT / "projected_boundary_analysis.glb"
scene.export(output)

print("\nExported:", output)

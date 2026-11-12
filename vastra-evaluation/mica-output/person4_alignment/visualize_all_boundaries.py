import numpy as np
import trimesh
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

data = np.load(ROOT / "vastra-evaluation/vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]

mask = np.load(
    ROOT / "phase3_2/diagnostics/full_face_candidate/"
    "full_face_triangle_mask.npy"
)

body = trimesh.Trimesh(
    vertices=vertices,
    faces=faces[~mask],
    process=False
)

scene = trimesh.Scene()

body.visual.face_colors = [155, 155, 165, 255]
scene.add_geometry(body, node_name="MHR_Body")

mhr_loop = np.load(OUT / "mhr_facial_boundary_ordered.npy")

mica = np.load(OUT / "mica_head_person4_fresh_aligned_vertices.npy")

mica_mesh = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
)

mica_mesh.vertices = mica
mica_mesh.visual.face_colors = [195, 195, 205, 255]
scene.add_geometry(mica_mesh, node_name="Fresh_MICA_Head")

def add_loop(name, points, color, radius=0.0025):
    curve = trimesh.load_path(
        np.stack([points, np.roll(points, -1, axis=0)], axis=1)
    )
    curve.colors = np.tile(color, (len(curve.entities), 1))
    scene.add_geometry(curve, node_name=name)

    # Add visible spheres at loop vertices.
    markers = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    for i, point in enumerate(points):
        marker = markers.copy()
        marker.apply_translation(point)
        marker.visual.vertex_colors = color
        scene.add_geometry(marker, node_name=f"{name}_point_{i}")

add_loop(
    "MHR_178_boundary_RED",
    mhr_loop,
    [255, 50, 50, 255]
)

for i, color in [(0, [50, 120, 255, 255]), (1, [50, 220, 100, 255])]:
    ids = np.load(OUT / f"fresh_mica_boundary_component_{i}.npy")
    points = mica[ids]
    add_loop(f"MICA_boundary_{i}", points, color)

output = OUT / "all_boundaries_visualization.glb"
scene.export(output)

print("Exported:", output)
print("MHR loop vertices:", len(mhr_loop))
print("MICA boundary 0:", len(np.load(OUT / "fresh_mica_boundary_component_0.npy")))
print("MICA boundary 1:", len(np.load(OUT / "fresh_mica_boundary_component_1.npy")))

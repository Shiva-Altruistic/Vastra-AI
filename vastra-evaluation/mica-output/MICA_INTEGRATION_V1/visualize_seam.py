import numpy as np
import trimesh
from pathlib import Path

out = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
corr = np.load(out / "ordered_seam_correspondence.npz")

mhr = corr["mhr_boundary_points"]
projected = corr["mica_projected_points"]

mica = trimesh.load(
    out / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

scene = trimesh.Scene()

# MICA surface
surface = mica.copy()
surface.visual.face_colors = [190, 190, 190, 255]
scene.add_geometry(surface, geom_name="MICA_Surface")

def add_spheres(points, radius, color, name):
    meshes = [
        trimesh.creation.icosphere(subdivisions=1, radius=radius)
        for _ in points
    ]
    for mesh, point in zip(meshes, points):
        mesh.apply_translation(point)
        mesh.visual.face_colors = color
    combined = trimesh.util.concatenate(meshes)
    scene.add_geometry(combined, geom_name=name)

def add_tubes(points, radius, color, name, closed=False):
    segments = []
    count = len(points) if closed else len(points) - 1
    for i in range(count):
        a = points[i]
        b = points[(i + 1) % len(points)]
        direction = b - a
        length = np.linalg.norm(direction)
        if length < 1e-9:
            continue
        tube = trimesh.creation.cylinder(
            radius=radius,
            height=length,
            sections=6
        )
        tube.apply_transform(
            trimesh.geometry.align_vectors([0, 0, 1], direction)
        )
        tube.apply_translation((a + b) / 2)
        tube.visual.face_colors = color
        segments.append(tube)

    if segments:
        scene.add_geometry(
            trimesh.util.concatenate(segments),
            geom_name=name
        )

# Visible boundary markers and correspondences
add_spheres(mhr, 0.003, [255, 30, 30, 255], "MHR_Red_Boundary")
add_spheres(projected, 0.003, [0, 220, 255, 255], "MICA_Cyan_Projection")

for a, b in zip(mhr, projected):
    add_tubes(
        np.array([a, b]),
        0.0012,
        [255, 220, 0, 255],
        "Correspondence"
    )

add_tubes(
    projected,
    0.0015,
    [0, 255, 60, 255],
    "MICA_Projected_Loop",
    closed=True
)

path = out / "seam_correspondence_visible.glb"
scene.export(path)

print("Exported:", path)
print("Boundary points:", len(mhr))
print("Projection points:", len(projected))

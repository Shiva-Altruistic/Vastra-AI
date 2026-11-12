import numpy as np
import trimesh
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

data = np.load(ROOT / "vastra-evaluation/vastra.npz")

vertices = data["original_vertices"]
faces = data["faces"]
joints = data["pred_joint_coords"]
keypoints = data["pred_keypoints_3d"]

mica_vertices = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_center = mica_vertices.mean(axis=0)

mhr_center = vertices.mean(axis=0)

print("\n--- MHR JOINT DATA ---")
print("Joint shape:", joints.shape)
print("Keypoint shape:", keypoints.shape)
print("MHR body center:", mhr_center)
print("MICA head center:", mica_center)

# Show joints near the MICA head/neck region.
# Native MHR coordinates: head and neck have negative Y values.
distance_to_mica = np.linalg.norm(
    joints - mica_center[None, :],
    axis=1
)

region = (
    (joints[:, 1] < -1.20) &
    (joints[:, 1] > -1.90) &
    (distance_to_mica < 0.50)
)

indices = np.where(region)[0]

print("\n--- JOINTS NEAR HEAD / NECK ---")
for i in indices:
    print(
        f"Joint {i:3d}: "
        f"position={joints[i]}, "
        f"distance_to_MICA_center={distance_to_mica[i]*1000:.1f} mm"
    )

# Show the closest joints regardless of region threshold.
print("\n--- 20 CLOSEST JOINTS TO MICA CENTER ---")
for i in np.argsort(distance_to_mica)[:20]:
    print(
        f"Joint {i:3d}: "
        f"position={joints[i]}, "
        f"distance={distance_to_mica[i]*1000:.1f} mm"
    )

# Show facial landmark center for reference.
facial = np.load(
    OUT / "person4_238_facial_keypoints.npy"
)
facial_center = facial.mean(axis=0)

print("\nFacial landmark center:", facial_center)
print("MICA center:", mica_center)

# Find mesh vertices near the head/neck region.
region_vertices = np.where(
    (vertices[:, 1] < -1.20) &
    (vertices[:, 1] > -1.90) &
    (np.linalg.norm(vertices - mica_center, axis=1) < 0.35)
)[0]

print("\nNearby MHR vertices:", len(region_vertices))

# Diagnostic scene.
scene = trimesh.Scene()

body = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)
body.visual.face_colors = [175, 175, 185, 150]
scene.add_geometry(body, node_name="Original_MHR")

head = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=trimesh.load(
        ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
        force="mesh",
        process=False
    ).faces,
    process=False
)
head.visual.face_colors = [220, 220, 230, 180]
scene.add_geometry(head, node_name="Aligned_MICA")

# Add all predicted joints as visible spheres.
for i, point in enumerate(joints):
    sphere = trimesh.creation.icosphere(
        subdivisions=2,
        radius=0.006
    )
    sphere.apply_translation(point)

    if i in indices:
        sphere.visual.vertex_colors = [255, 60, 50, 255]
    else:
        sphere.visual.vertex_colors = [80, 160, 255, 255]

    scene.add_geometry(
        sphere,
        node_name=f"joint_{i}"
    )

# Mark the MICA center.
marker = trimesh.creation.icosphere(
    subdivisions=3,
    radius=0.012
)
marker.apply_translation(mica_center)
marker.visual.vertex_colors = [50, 255, 80, 255]
scene.add_geometry(marker, node_name="MICA_Center")

output = OUT / "mhr_head_neck_joint_diagnostic.glb"
scene.export(output)

print("\nExported:", output)

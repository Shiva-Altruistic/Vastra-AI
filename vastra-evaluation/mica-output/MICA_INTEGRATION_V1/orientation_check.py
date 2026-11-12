import numpy as np
import trimesh
from pathlib import Path

root = Path("vastra-evaluation")
out = root / "mica-output/MICA_INTEGRATION_V1"

data = np.load(root / "vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]

mask = np.load(
    Path("phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy")
).astype(bool)

mica = trimesh.load(
    out / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

# Original complete MHR avatar.
original = trimesh.Trimesh(
    vertices=vertices.copy(),
    faces=faces.copy(),
    process=False
)

# Candidate body and MICA head.
body = trimesh.Trimesh(
    vertices=vertices.copy(),
    faces=faces[~mask].copy(),
    process=False
)

scene = trimesh.Scene()

# Original on the left.
scene.add_geometry(
    original,
    geom_name="Original_MHR",
    transform=trimesh.transformations.translation_matrix([-0.4, 0, 0])
)

# Candidate on the right.
scene.add_geometry(
    body,
    geom_name="Candidate_MHR_Body",
    transform=trimesh.transformations.translation_matrix([0.4, 0, 0])
)

scene.add_geometry(
    mica.copy(),
    geom_name="Candidate_MICA_Head",
    transform=trimesh.transformations.translation_matrix([0.4, 0, 0])
)

# Coordinate axes at the world origin.
axes = trimesh.creation.axis(
    origin_size=0.025,
    axis_length=0.25
)
scene.add_geometry(axes, geom_name="World_Axes")

path = out / "vastra_orientation_comparison.glb"
scene.export(path)

print("ORIGINAL MHR bounds:")
print(original.bounds)
print("Original height along X/Y/Z:", np.ptp(vertices, axis=0))

print("\nMICA head bounds:")
print(mica.bounds)

print("\nExported:", path)

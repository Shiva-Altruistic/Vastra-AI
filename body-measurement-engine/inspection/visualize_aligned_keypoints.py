
import numpy as np
import matplotlib.pyplot as plt
import trimesh
from pathlib import Path

BASE = Path("outputs")
OUT = Path("body-measurement-engine/inspection")
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(BASE / "person_person_0.npz")

vertices = data["vertices"].astype(np.float64)
faces = data["faces"]
keypoints_original = data["pred_keypoints_3d"].astype(np.float64)

camera_translation = data["camera_translation"].astype(
    np.float64
).reshape(1, 3)

# Match the transformation used in demo.py
axis_conversion = np.array([1.0, -1.0, -1.0])

keypoints_aligned = (
    keypoints_original + camera_translation
) * axis_conversion

print("=" * 60)
print("SAM 3D COORDINATE ALIGNMENT TEST")
print("=" * 60)

print("Camera translation:", camera_translation)

print("\nMesh bounds:")
print(vertices.min(axis=0))
print(vertices.max(axis=0))

print("\nOriginal keypoint bounds:")
print(keypoints_original.min(axis=0))
print(keypoints_original.max(axis=0))

print("\nAligned keypoint bounds:")
print(keypoints_aligned.min(axis=0))
print(keypoints_aligned.max(axis=0))

print("\nKeypoint coordinates:")
for i, point in enumerate(keypoints_aligned):
    print(f"{i:02d}: {point}")

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

print("\nMesh watertight:", mesh.is_watertight)

fig, axes = plt.subplots(1, 3, figsize=(20, 9))

projections = [
    (0, 1, "X-Y"),
    (2, 1, "Z-Y"),
    (0, 2, "X-Z")
]

sample = vertices[::4]

for ax, (a, b, title) in zip(axes, projections):

    ax.scatter(
        sample[:, a],
        sample[:, b],
        s=0.15,
        alpha=0.2,
        label="Mesh"
    )

    ax.scatter(
        keypoints_aligned[:, a],
        keypoints_aligned[:, b],
        s=18,
        color="red",
        label="Aligned keypoints"
    )

    for i, point in enumerate(keypoints_aligned):
        ax.annotate(
            str(i),
            (point[a], point[b]),
            fontsize=6
        )

    ax.set_title(title)
    ax.set_xlabel(["X", "Y", "Z"][a])
    ax.set_ylabel(["X", "Y", "Z"][b])
    ax.set_aspect("equal")
    ax.grid(True)
    ax.legend()

plt.tight_layout()

output = OUT / "aligned_keypoints.png"
plt.savefig(output, dpi=180)
plt.close()

print("\nVisualization saved:", output)

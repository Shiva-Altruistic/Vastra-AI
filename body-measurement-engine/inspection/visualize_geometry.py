
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path("outputs")
OUT = Path("body-measurement-engine/inspection")
OUT.mkdir(parents=True, exist_ok=True)

npz = np.load(BASE / "person_person_0.npz")

vertices = npz["vertices"]
original_vertices = npz["original_vertices"]
faces = npz["faces"]
keypoints = npz["pred_keypoints_3d"]

print("=" * 60)
print("BODY GEOMETRY ANALYSIS")
print("=" * 60)

print("Vertices:", vertices.shape)
print("Faces:", faces.shape)
print("Keypoints:", keypoints.shape)

for i, axis in enumerate(["X", "Y", "Z"]):
    print(
        f"{axis}: "
        f"Min={vertices[:, i].min():.5f}, "
        f"Max={vertices[:, i].max():.5f}, "
        f"Extent={np.ptp(vertices[:, i]):.5f}"
    )

print("\nKeypoint coordinate ranges:")

for i, axis in enumerate(["X", "Y", "Z"]):
    print(
        f"{axis}: "
        f"{keypoints[:, i].min():.5f} to "
        f"{keypoints[:, i].max():.5f}"
    )

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

print("\nWatertight:", mesh.is_watertight)
print("Volume:", mesh.volume)
print("Surface area:", mesh.area)

fig, axes = plt.subplots(1, 3, figsize=(18, 8))

projections = [
    (0, 1, "X-Y projection"),
    (2, 1, "Z-Y projection"),
    (0, 2, "X-Z projection")
]

sample = vertices[::4]

for ax, (a, b, title) in zip(axes, projections):

    ax.scatter(
        sample[:, a],
        sample[:, b],
        s=0.15,
        alpha=0.25
    )

    ax.scatter(
        keypoints[:, a],
        keypoints[:, b],
        s=12,
        color="red"
    )

    for i, point in enumerate(keypoints):
        ax.annotate(
            str(i),
            (point[a], point[b]),
            fontsize=5
        )

    ax.set_title(title)
    ax.set_xlabel(["X", "Y", "Z"][a])
    ax.set_ylabel(["X", "Y", "Z"][b])
    ax.set_aspect("equal")
    ax.grid(True)

plt.tight_layout()

output = OUT / "body_geometry.png"
plt.savefig(output, dpi=180)
plt.close()

difference = np.linalg.norm(
    vertices - original_vertices,
    axis=1
)

print("\nOriginal vs exported vertex comparison:")
print("Mean difference:", difference.mean())
print("Maximum difference:", difference.max())

print("\nGEOMETRY INSPECTION COMPLETE")

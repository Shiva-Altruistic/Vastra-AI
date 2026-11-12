import trimesh
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path

glb = Path("avatar-viewer/public/models/person_3_rigged.glb")
out = Path("phase3_2/diagnostics")
out.mkdir(parents=True, exist_ok=True)

mesh = trimesh.load(glb, force="mesh", process=False)
vertices = np.asarray(mesh.vertices)
faces = np.asarray(mesh.faces)

y = vertices[:, 1]
print("VERTEX Y-COORDINATE DISTRIBUTION")
for p in [70, 75, 80, 85, 90, 92, 95, 97, 99, 100]:
    print(f"  P{p}: {np.percentile(y, p):.5f}")

# Highlight the upper 12% of mesh vertices as a head-region candidate.
threshold = np.percentile(y, 88)
face_y = vertices[faces, 1].mean(axis=1)
head_faces = faces[face_y >= threshold]

print("\nMesh vertices:", len(vertices))
print("Mesh faces:", len(faces))
print("Candidate region threshold:", threshold)
print("Candidate faces:", len(head_faces))

fig = plt.figure(figsize=(16, 6))
views = [
    (0, 0, "Side view"),
    (0, 90, "Front/back view"),
    (90, 0, "Top view"),
]

for i, (elev, azim, title) in enumerate(views, 1):
    ax = fig.add_subplot(1, 3, i, projection="3d")
    ax.scatter(
        vertices[:, 0], vertices[:, 1], vertices[:, 2],
        s=0.15, alpha=0.12
    )
    if len(head_faces):
        polygons = vertices[head_faces]
        collection = Poly3DCollection(
            polygons, facecolor="red", edgecolor="none", alpha=0.75
        )
        ax.add_collection3d(collection)

    ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
    ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
    ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())
    ax.set_box_aspect(np.ptp(vertices, axis=0))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

plt.tight_layout()
path = out / "mhr_head_region_diagnostic.png"
plt.savefig(path, dpi=180)
print("\nSaved:", path)

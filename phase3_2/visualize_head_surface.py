import numpy as np
import trimesh
import matplotlib.pyplot as plt
from pathlib import Path

glb = "avatar-viewer/public/models/person_3_rigged.glb"
out = Path("phase3_2/diagnostics")
out.mkdir(parents=True, exist_ok=True)

mesh = trimesh.load(glb, force="mesh", process=False)
vertices = np.asarray(mesh.vertices)
faces = np.asarray(mesh.faces)

# Isolate an upper-head candidate region for visualization only.
threshold = np.percentile(vertices[:, 1], 88)
face_mask = vertices[faces, 1].mean(axis=1) >= threshold
head_faces = faces[face_mask]
used_vertices = np.unique(head_faces)
head_vertices = vertices[used_vertices]

print("Candidate vertices:", len(used_vertices))
print("Candidate faces:", len(head_faces))
print("Candidate bounds:")
print("X:", head_vertices[:, 0].min(), head_vertices[:, 0].max())
print("Y:", head_vertices[:, 1].min(), head_vertices[:, 1].max())
print("Z:", head_vertices[:, 2].min(), head_vertices[:, 2].max())

fig = plt.figure(figsize=(15, 10))
views = [
    (0, 0, "Side"),
    (0, 90, "Front"),
    (0, 180, "Opposite side"),
    (90, 0, "Top"),
]

for i, (elev, azim, label) in enumerate(views, 1):
    ax = fig.add_subplot(2, 2, i, projection="3d")
    ax.plot_trisurf(
        head_vertices[:, 0],
        head_vertices[:, 1],
        head_vertices[:, 2],
        triangles=np.array([
            [np.where(used_vertices == a)[0][0],
             np.where(used_vertices == b)[0][0],
             np.where(used_vertices == c)[0][0]]
            for a, b, c in head_faces
        ]),
        linewidth=0,
        alpha=0.9
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(label)
    ax.set_box_aspect(np.ptp(head_vertices, axis=0))
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

plt.tight_layout()
path = out / "mhr_head_surface_closeup.png"
plt.savefig(path, dpi=180)
print("Saved:", path)

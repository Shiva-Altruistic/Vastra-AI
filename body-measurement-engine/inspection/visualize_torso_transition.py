from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "body-measurement-engine" / "inspection"

data = np.load(ROOT / "outputs" / "person_person_0.npz")

vertices = data["vertices"].astype(float)
faces = data["faces"].astype(np.int64)
kp = data["pred_keypoints_3d"].astype(float)
translation = data["camera_translation"].astype(float).reshape(1, 3)

kp = (kp + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (kp[9] + kp[10]) / 2
shoulder = (kp[5] + kp[6]) / 2
span = shoulder[1] - hip[1]

fractions = [0.75, 0.775, 0.78, 0.785, 0.79, 0.795, 0.80]

fig = plt.figure(figsize=(15, 10))
ax = fig.add_subplot(111, projection="3d")

# Downsample mesh surface for readable plotting.
face_step = max(1, len(faces) // 12000)
sampled_faces = faces[::face_step]
surface = Poly3DCollection(
    vertices[sampled_faces],
    alpha=0.12,
    linewidths=0.05,
)
ax.add_collection3d(surface)

colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(fractions)))

print("SECTION CONTOUR DETAILS")

for fraction, color in zip(fractions, colors):
    y = hip[1] + fraction * span

    section = mesh.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0],
    )

    if section is None:
        print(f"{fraction:.3f}: no intersection")
        continue

    planar, transform = section.to_2D()
    entities = planar.entities

    print(
        f"{fraction:.3f} | Y={y:.5f} | "
        f"entities={len(entities)} | "
        f"closed={sum(e.closed for e in entities)}"
    )

    for entity in entities:
        points = planar.vertices[entity.points]
        points_3d = trimesh.transform_points(
            np.column_stack([
                points,
                np.zeros(len(points))
            ]),
            transform,
        )
        ax.plot(
            points_3d[:, 0],
            points_3d[:, 1],
            points_3d[:, 2],
            color=color,
            linewidth=2,
            label=f"{fraction:.3f}",
        )

ax.set_xlim(vertices[:, 0].min(), vertices[:, 0].max())
ax.set_ylim(vertices[:, 1].min(), vertices[:, 1].max())
ax.set_zlim(vertices[:, 2].min(), vertices[:, 2].max())
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_title("Torso Cross-Sections: Upper-Torso Transition")
ax.legend(title="Hip-shoulder fraction", fontsize=8)
ax.set_box_aspect(np.ptp(vertices, axis=0))

fig.tight_layout()
path = OUT / "torso_transition_3d.png"
fig.savefig(path, dpi=180)
plt.close(fig)

print(f"\nSaved: {path}")

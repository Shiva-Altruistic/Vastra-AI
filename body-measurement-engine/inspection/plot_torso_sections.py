import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mesh = trimesh.load(
    "outputs/person_person_0.obj",
    process=False
)

npz = np.load("outputs/person_person_0.npz")
raw = np.asarray(npz["pred_keypoints_3d"], dtype=float)
translation = np.asarray(npz["camera_translation"], dtype=float).reshape(3)

aligned = (
    raw + translation
) * np.array([1.0, -1.0, -1.0])

shoulder_y = float(np.mean(aligned[[5, 6], 1]))
hip_y = float(np.mean(aligned[[9, 10], 1]))

levels = np.linspace(shoulder_y - 0.03, hip_y + 0.03, 15)

fig, axes = plt.subplots(3, 5, figsize=(18, 11))
axes = axes.flatten()

for ax, y in zip(axes, levels):
    section = mesh.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0]
    )

    ax.set_title(f"Y = {y:.3f}")

    if section is not None:
        for contour in section.discrete:
            points = np.asarray(contour)

            if len(points) < 3:
                continue

            ax.plot(
                points[:, 0],
                points[:, 2],
                linewidth=1.2
            )

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)

fig.suptitle(
    "SAM 3D Body — Horizontal Cross-Sections",
    fontsize=16
)

plt.tight_layout()
output = "body-measurement-engine/inspection/torso_sections.png"
plt.savefig(output, dpi=180, bbox_inches="tight")

print(f"Saved diagnostic image: {output}")
print(f"Shoulder reference Y: {shoulder_y:.4f}")
print(f"Hip landmark reference Y: {hip_y:.4f}")

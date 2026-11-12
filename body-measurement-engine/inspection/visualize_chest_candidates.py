from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
data = np.load(ROOT / "outputs" / "person_person_0.npz")

vertices = data["vertices"].astype(float)
faces = data["faces"].astype(np.int64)
kp = data["pred_keypoints_3d"].astype(float)
translation = data["camera_translation"].reshape(-1, 3)[0]

kp = (kp + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (kp[9] + kp[10]) / 2
shoulder = (kp[5] + kp[6]) / 2

fractions = [0.70, 0.72, 0.74, 0.76, 0.78, 0.790, 0.795, 0.797]

fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection="3d")

# Mesh surface
ax.plot_trisurf(
    vertices[:, 0],
    vertices[:, 2],
    vertices[:, 1],
    triangles=faces,
    color="lightsteelblue",
    alpha=0.22,
    linewidth=0,
)

# Landmark locations
landmark_ids = {
    "R shoulder": 5,
    "L shoulder": 6,
    "R acromion": 67,
    "L acromion": 68,
    "Neck": 69,
}

for name, idx in landmark_ids.items():
    p = kp[idx]
    ax.scatter(p[0], p[2], p[1], s=45, label=name)
    ax.text(p[0], p[2], p[1], name, fontsize=8)

# Hip and shoulder midpoint reference
ax.scatter(hip[0], hip[2], hip[1], color="black", s=45, label="Hip midpoint")
ax.scatter(shoulder[0], shoulder[2], shoulder[1], color="red", s=45, label="Shoulder midpoint")

# Cross-section contours
for fraction in fractions:
    origin = hip + fraction * (shoulder - hip)
    section = mesh.section(
        plane_origin=origin,
        plane_normal=np.array([0.0, 1.0, 0.0]),
    )

    if section is None:
        continue

    paths = section.discrete

    for path in paths:
        path = np.asarray(path)
        if len(path) < 3:
            continue

        ax.plot(
            path[:, 0],
            path[:, 2],
            np.full(len(path), origin[1]),
            linewidth=1.5,
        )

ax.set_xlabel("X")
ax.set_ylabel("Z")
ax.set_zlabel("Y (vertical)")
ax.set_title("Chest Candidate Levels and Anatomical Landmarks")
ax.legend(loc="upper left", fontsize=8)

ax.view_init(elev=12, azim=-70)
plt.tight_layout()

out = ROOT / "body-measurement-engine" / "inspection" / "chest_candidates_3d.png"
plt.savefig(out, dpi=180)
print(f"Saved: {out}")

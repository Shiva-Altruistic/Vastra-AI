from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "body_aligned_geometry.npz"
OUT = Path(__file__).resolve().parent / "hip_candidate_contours.png"

data = np.load(DATA)
vertices = data["vertices"]
faces = data["faces"]
keypoints = data["aligned_keypoints"]

hip_points = keypoints[[9, 10]]
hip_center = hip_points[:, [0, 2]].mean(axis=0)
hip_y = float(hip_points[:, 1].mean())

levels = [
    ("Hip landmark level", hip_y),
    ("Closest contour centre", -0.035863),
    ("Lower hip region", -0.055863),
    ("Near leg-split transition", -0.080863),
]

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

fig, axes = plt.subplots(2, 2, figsize=(13, 11))

for ax, (label, y) in zip(axes.ravel(), levels):
    section = mesh.section(
        plane_origin=[0.0, y, 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    ax.set_title(f"{label}\nY = {y:.5f}")
    ax.set_xlabel("Aligned X")
    ax.set_ylabel("Aligned Z")

    ax.scatter(
        hip_center[0], hip_center[1],
        marker="+", s=120, linewidths=2,
        label="Hip landmark centre",
    )

    if section is None:
        ax.text(
            0.5, 0.5, "No section",
            transform=ax.transAxes,
            ha="center", va="center",
        )
        continue

    candidates = []

    for loop in section.discrete:
        points = np.asarray(loop)[:, [0, 2]]

        if len(points) < 3:
            continue

        if not np.allclose(points[0], points[-1]):
            points = np.vstack([points, points[0]])

        center = points[:-1].mean(axis=0)
        distance = float(np.linalg.norm(center - hip_center))
        perimeter = float(
            np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        )

        candidates.append((distance, points, perimeter, center))

    candidates.sort(key=lambda item: item[0])

    for index, (distance, points, perimeter, center) in enumerate(candidates):
        selected = index == 0

        ax.plot(
            points[:, 0],
            points[:, 1],
            linewidth=2.5 if selected else 1.0,
            alpha=1.0 if selected else 0.55,
            label=(
                f"Nearest loop: P={perimeter:.3f}, d={distance:.4f}"
                if selected else f"Other loop {index}"
            ),
        )

        if selected:
            ax.scatter(center[0], center[1], marker="x", s=55)

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

fig.suptitle("Hip-region cross-section identity inspection", fontsize=15)
fig.tight_layout()
fig.savefig(OUT, dpi=180, bbox_inches="tight")

print(f"Saved: {OUT}")
print(f"Hip landmark Y: {hip_y:.6f}")
print(f"Hip landmark centre XZ: {hip_center}")
print("\nInspected levels:")

for label, y in levels:
    print(f"{label:30s} Y={y:.6f}")

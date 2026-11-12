from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

MESH_PATH = ROOT / "outputs/person_person_0.obj"
NPZ_PATH = ROOT / "outputs/person_person_0.npz"
OUTPUT_DIR = ROOT / "body-measurement-engine/inspection"

mesh = trimesh.load(MESH_PATH, process=False)

with np.load(NPZ_PATH) as data:
    raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
    translation = np.asarray(
        data["camera_translation"], dtype=float
    ).reshape(3)

aligned = (
    raw + translation
) * np.array([1.0, -1.0, -1.0])

# MHR70 hip landmarks: indices 9 and 10.
hip_points = aligned[[9, 10]]
hip_y = float(np.mean(hip_points[:, 1]))

# Examine the transition from lower torso through pelvis into upper legs.
levels = np.linspace(hip_y + 0.10, hip_y - 0.16, 27)

fig, axes = plt.subplots(5, 6, figsize=(20, 16))
axes = axes.flatten()

print("\nLOWER PELVIS AND UPPER-LEG ANALYSIS")
print("=" * 105)
print("HIP LANDMARK Y:", round(hip_y, 5))
print("-" * 105)
print(
    "Y         LOOPS   CONTOUR DETAILS "
    "(area | perimeter | width | depth | center X)"
)
print("-" * 105)

profile = []

for i, y in enumerate(levels):
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    ax = axes[i]
    ax.set_title(f"Y = {y:.3f}")

    row = []

    if section is not None:
        for contour in section.discrete:
            points = np.asarray(contour, dtype=float)[:, [0, 2]]

            if len(points) < 3:
                continue

            if not np.isfinite(points).all():
                continue

            if np.linalg.norm(points[0] - points[-1]) < 1e-8:
                points = points[:-1]

            if len(points) < 3:
                continue

            closed = np.vstack([points, points[0]])

            perimeter = float(
                np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()
            )

            x = points[:, 0]
            z = points[:, 1]

            area = float(abs(
                0.5 * np.sum(
                    x * np.roll(z, -1) - np.roll(x, -1) * z
                )
            ))

            if area < 1e-8:
                continue

            item = {
                "points": points,
                "area": area,
                "perimeter": perimeter,
                "width": float(np.ptp(x)),
                "depth": float(np.ptp(z)),
                "center_x": float(np.mean(x)),
                "center_z": float(np.mean(z)),
            }
            row.append(item)

            ax.plot(points[:, 0], points[:, 1], linewidth=1.1)

    row.sort(key=lambda item: item["area"], reverse=True)

    print(f"\n{y: .4f}    {len(row):2d} contours")

    for j, item in enumerate(row):
        print(
            f"  {j + 1}. "
            f"area={item['area']:.5f} | "
            f"perimeter={item['perimeter']:.4f} | "
            f"width={item['width']:.4f} | "
            f"depth={item['depth']:.4f} | "
            f"center_x={item['center_x']:.4f}"
        )

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)

    profile.append({
        "y": float(y),
        "contours": row,
    })

# Hide unused panels.
for ax in axes[len(levels):]:
    ax.axis("off")

fig.suptitle(
    "SAM 3D — Lower Torso, Pelvis and Upper-Leg Cross-Sections",
    fontsize=16,
)
plt.tight_layout()

plot_path = OUTPUT_DIR / "lower_pelvis_sections.png"
plt.savefig(plot_path, dpi=180, bbox_inches="tight")

# Save all contour data without forcing equal contour sizes.
np.savez_compressed(
    OUTPUT_DIR / "lower_pelvis_contours.npz",
    y=np.array([item["y"] for item in profile]),
    contour_data=np.array(
        [
            np.array(
                [
                    np.array([
                        c["area"],
                        c["perimeter"],
                        c["width"],
                        c["depth"],
                        c["center_x"],
                        c["center_z"],
                    ])
                    for c in item["contours"]
                ],
                dtype=object,
            )
            for item in profile
        ],
        dtype=object,
    ),
)

print("\n" + "=" * 105)
print("Analysis complete.")
print("Hip landmark reference:", f"{hip_y:.5f}")
print("Vertical range:", f"{levels[-1]:.5f}", "to", f"{levels[0]:.5f}")
print("Diagnostic image:", plot_path)
print("Contour data: lower_pelvis_contours.npz")
print("All dimensions are mesh units, not centimetres.")

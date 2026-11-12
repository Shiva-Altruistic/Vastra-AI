from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "body_aligned_geometry.npz"
OUT = ROOT / "inspection" / "thigh_split_cross_sections.png"

data = np.load(INPUT)
vertices = data["vertices"]
faces = data["faces"]
keypoints = data["aligned_keypoints"]

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip_y = float(np.mean(keypoints[[9, 10], 1]))
hip_center = keypoints[[9, 10], :][:, [0, 2]].mean(axis=0)

# Dense sampling around the detected transition, plus lower-thigh references.
offsets = [-0.055, -0.065, -0.075, -0.080,
           -0.085863, -0.090, -0.100, -0.110, -0.130, -0.155]
levels = [hip_y + offset for offset in offsets]

def polygon_metrics(points):
    p = np.asarray(points)
    if len(p) < 3:
        return None

    x, z = p[:, 0], p[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(z, -1)) -
                     np.dot(z, np.roll(x, -1)))
    perimeter = np.linalg.norm(np.diff(
        np.vstack([p, p[0]]), axis=0), axis=1).sum()

    return {
        "area": area,
        "perimeter": perimeter,
        "width": np.ptp(x),
        "depth": np.ptp(z),
        "center": p.mean(axis=0),
    }

fig, axes = plt.subplots(2, 5, figsize=(19, 8))
axes = axes.ravel()

print("=" * 72)
print("THIGH SPLIT CROSS-SECTION INSPECTION")
print("=" * 72)
print(f"Hip landmark Y: {hip_y:.6f}")
print(f"Hip centre XZ:  {hip_center}")
print()

for ax, y, offset in zip(axes, levels, offsets):
    section = mesh.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0]
    )

    ax.set_title(f"Offset {offset:+.4f}\nY={y:.4f}")

    if section is None:
        ax.text(0.5, 0.5, "No intersection",
                ha="center", va="center", transform=ax.transAxes)
        continue

    loops = section.discrete
    records = []

    for loop in loops:
        points = np.asarray(loop)[:, [0, 2]]
        metrics = polygon_metrics(points)
        if metrics is None:
            continue
        records.append((points, metrics))

    records.sort(key=lambda item: item[1]["area"], reverse=True)

    for index, (points, m) in enumerate(records):
        closed = np.vstack([points, points[0]])
        ax.plot(closed[:, 0], closed[:, 1], linewidth=1.5)
        cx, cz = m["center"]
        ax.scatter(cx, cz, s=18)
        ax.annotate(
            f"{index}: A={m['area']:.3f}",
            (cx, cz), fontsize=7,
            xytext=(3, 3), textcoords="offset points"
        )

    ax.scatter(
        hip_center[0], hip_center[1],
        marker="x", s=65, linewidths=2,
        label="Hip landmark centre"
    )

    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.legend(fontsize=6, loc="best")

    print(
        f"offset={offset:+.6f} | loops={len(records)} | "
        + " | ".join(
            f"loop{i}: area={m['area']:.4f}, "
            f"P={m['perimeter']:.4f}, "
            f"centre=({m['center'][0]:.4f},{m['center'][1]:.4f})"
            for i, (_, m) in enumerate(records)
        )
    )

fig.suptitle(
    "Pelvis-to-upper-thigh transition: individual cross-section loops",
    fontsize=14
)
fig.tight_layout()
fig.savefig(OUT, dpi=180, bbox_inches="tight")

print()
print(f"Saved: {OUT}")

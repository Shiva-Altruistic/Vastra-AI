from pathlib import Path
import sys
import csv

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.pelvis_contour_tracker import (
    track_pelvis_contours,
    get_section_candidates,
)

MESH_PATH = ROOT / "outputs/person_person_0.obj"
NPZ_PATH = ROOT / "outputs/person_person_0.npz"
OUT = ROOT / "body-measurement-engine/inspection"

mesh = trimesh.load(MESH_PATH, process=False)

with np.load(NPZ_PATH) as data:
    raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
    translation = np.asarray(
        data["camera_translation"], dtype=float
    ).reshape(3)

aligned = (
    raw + translation[None, :]
) * np.array([1.0, -1.0, -1.0])

hip_y = float(np.mean(aligned[[9, 10], 1]))

# Fine sampling around the pelvis and upper-leg transition.
levels = np.arange(hip_y + 0.12, hip_y - 0.151, -0.005)

tracked, split_y, termination = track_pelvis_contours(
    mesh,
    levels,
    min_area=0.0005,
)

print("\nPELVIS CONTOUR TRACKING")
print("=" * 105)
print(f"Hip landmark Y: {hip_y:.5f}")
print(f"Termination: {termination}")
print(f"Detected leg split Y: {split_y if split_y is not None else 'Not detected'}")
print(f"Tracked sections: {len(tracked)}")
print("-" * 105)
print(
    f"{'Y':>9} {'PERIMETER':>12} {'WIDTH':>10} "
    f"{'DEPTH':>10} {'AREA':>11} {'CENTER X':>11} {'SCORE':>9}"
)

rows = []

for item in tracked:
    c = item.candidate
    print(
        f"{c.y:9.4f} {c.perimeter:12.5f} "
        f"{c.width:10.5f} {c.depth:10.5f} "
        f"{c.area:11.5f} {c.center_x:11.5f} "
        f"{item.tracking_score:9.4f}"
    )

    rows.append({
        "y": c.y,
        "perimeter_model_units": c.perimeter,
        "width_model_units": c.width,
        "depth_model_units": c.depth,
        "area_model_units_squared": c.area,
        "center_x": c.center_x,
        "center_z": c.center_z,
        "tracking_score": item.tracking_score,
        "status": item.status,
    })

csv_path = OUT / "pelvis_tracked_profile.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Identify the maximum perimeter among tracked candidate planes.
if rows:
    maximum = max(rows, key=lambda r: r["perimeter_model_units"])
    print("\nMAXIMUM TRACKED PELVIS PERIMETER")
    print(f"Y: {maximum['y']:.5f}")
    print(
        "Perimeter: "
        f"{maximum['perimeter_model_units']:.5f} model units"
    )
    print(
        "Width x depth: "
        f"{maximum['width_model_units']:.5f} x "
        f"{maximum['depth_model_units']:.5f}"
    )
    print("This is a geometric candidate, not a validated body measurement.")

# Profile plot
ys = [r["y"] for r in rows]
perimeters = [r["perimeter_model_units"] for r in rows]

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(ys, perimeters, marker="o", markersize=3)
ax.set_title("Tracked Pelvis Contour — Perimeter Profile")
ax.set_xlabel("Y coordinate (model units)")
ax.set_ylabel("Contour perimeter (model units)")
ax.grid(True, alpha=0.3)

if split_y is not None:
    ax.axvline(
        split_y,
        linestyle="--",
        label=f"Leg split: Y={split_y:.4f}",
    )
    ax.legend()

fig.tight_layout()
fig.savefig(OUT / "pelvis_tracked_profile.png", dpi=180)
plt.close(fig)

# Visual verification at selected tracked slices.
selected_indices = np.linspace(
    0, len(tracked) - 1, min(12, len(tracked))
).astype(int)

fig, axes = plt.subplots(3, 4, figsize=(15, 11))
axes = axes.flatten()

for ax, index in zip(axes, selected_indices):
    c = tracked[index].candidate
    p = np.vstack([c.points_xz, c.points_xz[0]])
    ax.plot(p[:, 0], p[:, 1])
    ax.set_title(f"Y = {c.y:.4f}")
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)

for ax in axes[len(selected_indices):]:
    ax.axis("off")

fig.suptitle("Tracked Pelvis Contours")
fig.tight_layout()
fig.savefig(OUT / "pelvis_tracked_sections.png", dpi=180)
plt.close(fig)

print("\nSaved:")
print(csv_path)
print(OUT / "pelvis_tracked_profile.png")
print(OUT / "pelvis_tracked_sections.png")
print("\nTRACKER EXECUTION COMPLETE")

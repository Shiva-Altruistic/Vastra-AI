from pathlib import Path
import sys
import csv

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "body-measurement-engine/inspection"

sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.pelvis_contour_tracker import track_pelvis_contours

mesh = trimesh.load(
    ROOT / "outputs/person_person_0.obj",
    process=False,
)

with np.load(ROOT / "outputs/person_person_0.npz") as data:
    raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
    translation = np.asarray(data["camera_translation"], dtype=float).reshape(3)

aligned = (
    raw + translation[None, :]
) * np.array([1.0, -1.0, -1.0])

hip_y = float(np.mean(aligned[[9, 10], 1]))
levels = np.arange(hip_y + 0.12, hip_y - 0.151, -0.005)

tracked, split_y, termination = track_pelvis_contours(mesh, levels)

if len(tracked) < 5:
    raise RuntimeError("Insufficient tracked sections for quality analysis")

rows = []

for item in tracked:
    c = item.candidate
    compactness = 4.0 * np.pi * c.area / (c.perimeter ** 2)

    rows.append({
        "y": c.y,
        "perimeter": c.perimeter,
        "area": c.area,
        "width": c.width,
        "depth": c.depth,
        "center_x": c.center_x,
        "center_z": c.center_z,
        "compactness": compactness,
    })

for i, row in enumerate(rows):
    if i == 0:
        row["perimeter_change_pct"] = 0.0
        row["area_change_pct"] = 0.0
    else:
        prev = rows[i - 1]
        row["perimeter_change_pct"] = (
            100.0 * (row["perimeter"] / prev["perimeter"] - 1.0)
        )
        row["area_change_pct"] = (
            100.0 * (row["area"] / prev["area"] - 1.0)
        )

    distance_to_split = (
        abs(row["y"] - split_y) if split_y is not None else np.nan
    )
    row["distance_to_split"] = distance_to_split

    # Final 3 tracked slices are treated as transition-adjacent.
    row["transition_adjacent"] = (
        split_y is not None and distance_to_split <= 0.0151
    )

# Export all geometric quality indicators.
csv_path = OUT / "pelvis_quality_analysis.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nPELVIS GEOMETRIC QUALITY ANALYSIS")
print("=" * 100)
print(f"Detected split Y: {split_y}")
print(f"Termination: {termination}")
print(f"Tracked sections: {len(rows)}")
print("-" * 100)

print(
    f"{'Y':>9} {'PERIMETER':>11} {'COMPACT':>9} "
    f"{'P CHANGE %':>11} {'A CHANGE %':>11} {'SPLIT GAP':>10} {'FLAG':>18}"
)

for r in rows:
    flag = "TRANSITION ZONE" if r["transition_adjacent"] else "TRACKED"

    print(
        f"{r['y']:9.4f} {r['perimeter']:11.5f} "
        f"{r['compactness']:9.4f} "
        f"{r['perimeter_change_pct']:11.2f} "
        f"{r['area_change_pct']:11.2f} "
        f"{r['distance_to_split']:10.4f} {flag:>18}"
    )

max_row = max(rows, key=lambda r: r["perimeter"])
safe_rows = [r for r in rows if not r["transition_adjacent"]]

print("\nPERIMETER EXTREMA")
print(
    f"Overall maximum: {max_row['perimeter']:.5f} "
    f"at Y={max_row['y']:.5f}"
)

if safe_rows:
    safe_max = max(safe_rows, key=lambda r: r["perimeter"])
    print(
        f"Maximum outside transition zone: {safe_max['perimeter']:.5f} "
        f"at Y={safe_max['y']:.5f}"
    )

# Three-panel diagnostic plot.
ys = [r["y"] for r in rows]

fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)

axes[0].plot(ys, [r["perimeter"] for r in rows], marker="o")
axes[0].set_ylabel("Perimeter")
axes[0].set_title("Pelvis contour perimeter")

axes[1].plot(ys, [r["area"] for r in rows], marker="o")
axes[1].set_ylabel("Area")
axes[1].set_title("Cross-section area")

axes[2].plot(ys, [r["compactness"] for r in rows], marker="o")
axes[2].set_ylabel("4πA / P²")
axes[2].set_title("Contour compactness")
axes[2].set_xlabel("Y coordinate (model units)")

for ax in axes:
    ax.grid(True, alpha=0.3)
    if split_y is not None:
        ax.axvline(split_y, linestyle="--", label="Detected leg split")
        ax.legend()

fig.tight_layout()
fig.savefig(OUT / "pelvis_quality_analysis.png", dpi=180)
plt.close(fig)

print("\nSaved:")
print(csv_path)
print(OUT / "pelvis_quality_analysis.png")

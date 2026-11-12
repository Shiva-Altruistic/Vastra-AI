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

mesh = trimesh.load(ROOT / "outputs/person_person_0.obj", process=False)

with np.load(ROOT / "outputs/person_person_0.npz") as data:
    raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
    translation = np.asarray(data["camera_translation"], dtype=float).reshape(3)

aligned = (raw + translation[None, :]) * np.array([1.0, -1.0, -1.0])
hip_y = float(np.mean(aligned[[9, 10], 1]))

levels = np.arange(hip_y + 0.12, hip_y - 0.151, -0.005)
tracked, split_y, termination = track_pelvis_contours(mesh, levels)

if split_y is None or len(tracked) < 5:
    raise RuntimeError("Cannot select a hip candidate without a detected split and sufficient tracked sections.")

# Exclude contours within this distance of the detected topology split.
TRANSITION_MARGIN = 0.0151

records = []

for item in tracked:
    c = item.candidate
    split_gap = abs(c.y - split_y)
    compactness = 4.0 * np.pi * c.area / (c.perimeter ** 2)

    records.append({
        "y": c.y,
        "perimeter": c.perimeter,
        "area": c.area,
        "width": c.width,
        "depth": c.depth,
        "center_x": c.center_x,
        "center_z": c.center_z,
        "compactness": compactness,
        "split_gap": split_gap,
        "transition": split_gap <= TRANSITION_MARGIN,
        "points_xz": c.points_xz,
    })

eligible = [r for r in records if not r["transition"]]

if not eligible:
    raise RuntimeError("No sections remain outside the transition region.")

# Rank eligible planes by perimeter. This is a geometric candidate,
# not proof of anatomical hip-circumference accuracy.
eligible.sort(key=lambda r: r["perimeter"], reverse=True)
selected = eligible[0]

print("\nHIP CIRCUMFERENCE GEOMETRIC CANDIDATE")
print("=" * 72)
print(f"Split plane Y:                 {split_y:.6f}")
print(f"Transition exclusion margin:  {TRANSITION_MARGIN:.4f}")
print(f"Selected plane Y:             {selected['y']:.6f}")
print(f"Perimeter:                    {selected['perimeter']:.6f} model units")
print(f"Width:                        {selected['width']:.6f} model units")
print(f"Depth:                        {selected['depth']:.6f} model units")
print(f"Cross-section area:           {selected['area']:.6f} model units squared")
print(f"Compactness:                  {selected['compactness']:.6f}")
print(f"Distance from split:          {selected['split_gap']:.6f}")
print("\nTOP FIVE ELIGIBLE CANDIDATES")
print("-" * 72)
print(f"{'RANK':>5} {'Y':>11} {'PERIMETER':>13} {'COMPACTNESS':>13} {'SPLIT GAP':>12}")

for rank, r in enumerate(eligible[:5], start=1):
    print(
        f"{rank:5d} {r['y']:11.5f} {r['perimeter']:13.6f} "
        f"{r['compactness']:13.6f} {r['split_gap']:12.5f}"
    )

# Save selected contour points and metadata.
np.savez_compressed(
    OUT / "selected_hip_contour.npz",
    points_xz=selected["points_xz"],
    y=np.array(selected["y"]),
    perimeter=np.array(selected["perimeter"]),
    width=np.array(selected["width"]),
    depth=np.array(selected["depth"]),
    area=np.array(selected["area"]),
    compactness=np.array(selected["compactness"]),
    split_y=np.array(split_y),
)

# Save candidate table.
csv_rows = [
    {k: v for k, v in r.items() if k != "points_xz"}
    for r in records
]

with (OUT / "hip_candidate_ranking.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
    writer.writeheader()
    writer.writerows(csv_rows)

# Plot selected contour and neighboring sections.
nearby = sorted(
    records,
    key=lambda r: abs(r["y"] - selected["y"])
)[:7]

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

for r in nearby:
    p = np.vstack([r["points_xz"], r["points_xz"][0]])
    axes[0].plot(
        p[:, 0], p[:, 1],
        label=f"Y={r['y']:.3f}"
    )

axes[0].set_title("Selected Plane and Neighboring Contours")
axes[0].set_xlabel("X")
axes[0].set_ylabel("Z")
axes[0].set_aspect("equal")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8)

ys = [r["y"] for r in records]
perimeters = [r["perimeter"] for r in records]

axes[1].plot(ys, perimeters, marker="o", markersize=3)
axes[1].scatter(
    [selected["y"]],
    [selected["perimeter"]],
    marker="*",
    s=180,
    label="Selected candidate",
)
axes[1].axvline(
    split_y,
    linestyle="--",
    label="Detected leg split",
)
axes[1].set_title("Candidate Selection on Perimeter Profile")
axes[1].set_xlabel("Y coordinate")
axes[1].set_ylabel("Perimeter (model units)")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

fig.tight_layout()
fig.savefig(OUT / "selected_hip_candidate.png", dpi=180)
plt.close(fig)

print("\nSaved:")
print(OUT / "selected_hip_contour.npz")
print(OUT / "hip_candidate_ranking.csv")
print(OUT / "selected_hip_candidate.png")
print("\nSELECTION COMPLETE")
print("Result is a geometric candidate, not a calibrated centimetre measurement.")

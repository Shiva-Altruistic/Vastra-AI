import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "body-measurement-engine/inspection/torso_contours.npz"
OUTPUT = ROOT / "body-measurement-engine/inspection/torso_profile_validation.csv"
PLOT = ROOT / "body-measurement-engine/inspection/torso_profile.png"

with np.load(INPUT, allow_pickle=True) as data:
    y = np.asarray(data["y"], dtype=float)
    perimeter = np.asarray(data["perimeter"], dtype=float)
    confidence = np.asarray(data["confidence"], dtype=float)
    contours = data["points_xz"]

results = []

for i in range(len(y)):
    points = np.asarray(contours[i], dtype=float)
    center_x = float(np.mean(points[:, 0]))
    center_z = float(np.mean(points[:, 1]))

    if i == 0:
        perimeter_change = 0.0
        center_shift = 0.0
        status = "BASELINE"
    else:
        perimeter_change = abs(
            perimeter[i] - perimeter[i - 1]
        ) / max(perimeter[i - 1], 1e-12)

        previous = np.asarray(contours[i - 1], dtype=float)
        previous_center = previous.mean(axis=0)

        center_shift = float(
            np.linalg.norm(
                np.array([center_x, center_z]) - previous_center
            )
        )

        flags = []

        # Initial engineering review thresholds, not accuracy limits.
        if perimeter_change > 0.15:
            flags.append("PERIMETER_JUMP")

        if center_shift > 0.05:
            flags.append("CENTER_SHIFT")

        status = "REVIEW: " + ",".join(flags) if flags else "SMOOTH"

    results.append({
        "y": y[i],
        "perimeter": perimeter[i],
        "confidence": confidence[i],
        "perimeter_change_percent": perimeter_change * 100,
        "center_shift": center_shift,
        "status": status,
    })

print("\nTORSO PROFILE CONTINUITY VALIDATION")
print("=" * 100)
print("Y         PERIMETER  CONFIDENCE  CHANGE %  CENTER SHIFT  STATUS")
print("-" * 100)

for row in results:
    print(
        f"{row['y']: .4f}    "
        f"{row['perimeter']:.4f}      "
        f"{row['confidence']:.3f}       "
        f"{row['perimeter_change_percent']:6.2f}    "
        f"{row['center_shift']:.4f}       "
        f"{row['status']}"
    )

with open(OUTPUT, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(perimeter, y, marker="o", label="Extracted torso perimeter")

for row in results:
    if row["status"].startswith("REVIEW"):
        ax.annotate(
            "REVIEW",
            (row["perimeter"], row["y"]),
            xytext=(8, 5),
            textcoords="offset points",
        )

ax.set_xlabel("Perimeter (mesh units)")
ax.set_ylabel("Vertical position Y")
ax.set_title("Torso Perimeter Continuity")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig(PLOT, dpi=180)

review_count = sum(
    row["status"].startswith("REVIEW") for row in results
)

print("\nValidation summary")
print(f"Total sections: {len(results)}")
print(f"Sections requiring review: {review_count}")
print(f"CSV report: {OUTPUT}")
print(f"Profile plot: {PLOT}")
print("Note: review thresholds are preliminary engineering heuristics.")

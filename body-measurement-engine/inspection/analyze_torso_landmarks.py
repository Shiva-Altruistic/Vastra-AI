from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INSPECTION = ROOT / "body-measurement-engine" / "inspection"

TRACKING_FILE = INSPECTION / "torso_contour_tracking.csv"
OUTPUT_FILE = INSPECTION / "torso_landmark_candidates.csv"

with TRACKING_FILE.open(newline="") as f:
    rows = list(csv.DictReader(f))

valid = [
    r for r in rows
    if r["status"] == "TRACKED"
    and float(r["perimeter_cm"]) > 0
]

if len(valid) < 5:
    raise RuntimeError("Not enough reliable torso sections for landmark analysis.")

fractions = np.array([float(r["fraction"]) for r in valid])
perimeters = np.array([float(r["perimeter_cm"]) for r in valid])
widths = np.array([float(r["width_cm"]) for r in valid])
depths = np.array([float(r["depth_cm"]) for r in valid])
offsets = np.array([float(r["offset_cm"]) for r in valid])

# Three-point moving average, preserving original sample positions.
def smooth(values):
    padded = np.pad(values, (1, 1), mode="edge")
    return np.convolve(padded, np.ones(3) / 3.0, mode="valid")

p_smooth = smooth(perimeters)
w_smooth = smooth(widths)
d_smooth = smooth(depths)

candidates = []

for i in range(1, len(valid) - 1):
    is_minimum = (
        p_smooth[i] < p_smooth[i - 1]
        and p_smooth[i] <= p_smooth[i + 1]
    )
    is_maximum = (
        p_smooth[i] > p_smooth[i - 1]
        and p_smooth[i] >= p_smooth[i + 1]
    )

    if is_minimum or is_maximum:
        candidates.append({
            "fraction": fractions[i],
            "offset_cm": offsets[i],
            "perimeter_cm": perimeters[i],
            "smoothed_perimeter_cm": p_smooth[i],
            "width_cm": widths[i],
            "depth_cm": depths[i],
            "smoothed_width_cm": w_smooth[i],
            "smoothed_depth_cm": d_smooth[i],
            "geometric_extremum": "MINIMUM" if is_minimum else "MAXIMUM",
            "anatomical_label": "UNVALIDATED",
        })

with OUTPUT_FILE.open("w", newline="") as f:
    fields = list(candidates[0].keys()) if candidates else [
        "fraction", "offset_cm", "perimeter_cm",
        "smoothed_perimeter_cm", "width_cm", "depth_cm",
        "smoothed_width_cm", "smoothed_depth_cm",
        "geometric_extremum", "anatomical_label"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(candidates)

min_index = int(np.argmin(p_smooth))
max_index = int(np.argmax(p_smooth))

print("=" * 80)
print("TORSO GEOMETRIC LANDMARK ANALYSIS")
print("=" * 80)
print(f"Reliable sections: {len(valid)}")
print(
    f"Reliable vertical interval: "
    f"{fractions.min():.3f} to {fractions.max():.3f}"
)
print()

print("GLOBAL EXTREMA WITHIN THE RELIABLE REGION")
for label, i in [
    ("MINIMUM PERIMETER CANDIDATE", min_index),
    ("MAXIMUM PERIMETER CANDIDATE", max_index),
]:
    print(f"\n{label}")
    print(f"  Fraction:  {fractions[i]:.3f}")
    print(f"  Offset:    {offsets[i]:.2f} cm above hip landmark")
    print(f"  Perimeter: {perimeters[i]:.2f} cm")
    print(f"  Width:     {widths[i]:.2f} cm")
    print(f"  Depth:     {depths[i]:.2f} cm")

print("\nLOCAL PERIMETER EXTREMA")
if not candidates:
    print("No local extrema detected.")
else:
    for item in candidates:
        print(
            f"{item['geometric_extremum']:7s} | "
            f"fraction {item['fraction']:.3f} | "
            f"offset {item['offset_cm']:.2f} cm | "
            f"perimeter {item['perimeter_cm']:.2f} cm"
        )

print()
print(f"Saved: {OUTPUT_FILE}")
print("All candidates are geometric; anatomical labels require validation.")

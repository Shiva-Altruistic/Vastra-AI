from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INSPECTION = ROOT / "body-measurement-engine" / "inspection"

with (INSPECTION / "anatomical_region_profile.csv").open() as f:
    rows = list(csv.DictReader(f))

data = np.load(ROOT / "outputs" / "person_person_0.npz")
kp = data["pred_keypoints_3d"].astype(float)
T = data["camera_translation"].astype(float).reshape(1, 3)
kp = (kp + T) * np.array([1.0, -1.0, -1.0])

hip = (kp[9] + kp[10]) / 2
shoulder = (kp[5] + kp[6]) / 2
span = shoulder[1] - hip[1]

landmarks = [
    ("Neck", 69),
    ("Right shoulder", 5),
    ("Left shoulder", 6),
    ("Right acromion", 67),
    ("Left acromion", 68),
    ("Right elbow", 7),
    ("Left elbow", 8),
]

print("=" * 76)
print("LANDMARK HEIGHTS RELATIVE TO HIP-SHOULDER SPAN")
print("=" * 76)

for name, index in landmarks:
    fraction = (kp[index, 1] - hip[1]) / span
    offset_cm = (kp[index, 1] - hip[1]) * 98.6728
    print(f"{name:20s} fraction={fraction:.3f}  offset={offset_cm:.2f} cm")

print("\n" + "=" * 76)
print("ABRUPT GEOMETRIC CHANGES")
print("=" * 76)

abrupt = [r for r in rows if r["abrupt_change"].lower() == "true"]

for r in abrupt:
    print(
        f"fraction={float(r['fraction']):.3f} "
        f"offset={float(r['offset_cm']):6.2f} cm | "
        f"P={float(r['perimeter_smoothed_cm']):6.2f} | "
        f"W={float(r['width_smoothed_cm']):6.2f} | "
        f"D={float(r['depth_smoothed_cm']):6.2f} | "
        f"dP={float(r['perimeter_gradient_cm_per_cm']):+7.3f} | "
        f"dW={float(r['width_gradient_cm_per_cm']):+7.3f} | "
        f"dD={float(r['depth_gradient_cm_per_cm']):+7.3f}"
    )

print("\n" + "=" * 76)
print("PROFILE NEAR UPPER TORSO")
print("=" * 76)
print("fraction  offset_cm  perimeter  width  depth  centre_dist")

for r in rows:
    f = float(r["fraction"])
    if 0.68 <= f <= 0.80:
        print(
            f"{f:8.3f} "
            f"{float(r['offset_cm']):9.2f} "
            f"{float(r['perimeter_smoothed_cm']):10.2f} "
            f"{float(r['width_smoothed_cm']):6.2f} "
            f"{float(r['depth_smoothed_cm']):6.2f} "
            f"{float(r['centre_distance_cm']):11.2f}"
        )

print("\n" + "=" * 76)
print("PROFILE NEAR WAIST")
print("=" * 76)
for r in rows:
    f = float(r["fraction"])
    if 0.43 <= f <= 0.57:
        print(
            f"{f:.3f} | {float(r['offset_cm']):.2f} cm | "
            f"P={float(r['perimeter_smoothed_cm']):.2f} | "
            f"W={float(r['width_smoothed_cm']):.2f} | "
            f"D={float(r['depth_smoothed_cm']):.2f}"
        )

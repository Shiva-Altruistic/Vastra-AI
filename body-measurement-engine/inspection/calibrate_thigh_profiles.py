from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inspection" / "upper_thigh_tracking.csv"
OUTPUT = ROOT / "inspection" / "upper_thigh_measurements_cm.csv"

KNOWN_HEIGHT_CM = 175.0
MESH_HEIGHT = 1.77353847
SCALE = KNOWN_HEIGHT_CM / MESH_HEIGHT

with SOURCE.open(newline="") as f:
    rows = list(csv.DictReader(f))

measurements = []

for row in rows:
    if row.get("status") != "TRACKED":
        continue

    result = {
        "y_model_units": float(row["y"]),
        "height_from_hip_cm": float(row["offset"]) * SCALE,
        "pair_score": float(row["pair_score"]),
        "area_ratio": float(row["area_ratio"]),
        "separation_cm": float(row["separation"]) * SCALE,
    }

    for side in ("positive", "negative"):
        for metric in ("perimeter", "width", "depth"):
            key = f"{side}_{metric}"
            result[f"{key}_cm"] = float(row[key]) * SCALE

    measurements.append(result)

if not measurements:
    raise RuntimeError("No tracked thigh sections found in the input CSV.")

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=measurements[0].keys())
    writer.writeheader()
    writer.writerows(measurements)

print("=" * 65)
print("CALIBRATED UPPER-THIGH MEASUREMENTS")
print("=" * 65)
print(f"Known height:       {KNOWN_HEIGHT_CM:.2f} cm")
print(f"Mesh height:        {MESH_HEIGHT:.6f} units")
print(f"Scale:              {SCALE:.4f} cm/unit")
print(f"Tracked sections:   {len(measurements)}")

for side in ("positive", "negative"):
    perimeter = np.array([r[f"{side}_perimeter_cm"] for r in measurements])
    width = np.array([r[f"{side}_width_cm"] for r in measurements])
    depth = np.array([r[f"{side}_depth_cm"] for r in measurements])

    print(f"\n{side.upper()} X THIGH")
    print(f"Perimeter range:    {perimeter.min():.2f}–{perimeter.max():.2f} cm")
    print(f"Width range:        {width.min():.2f}–{width.max():.2f} cm")
    print(f"Depth range:        {depth.min():.2f}–{depth.max():.2f} cm")

print("\nSAMPLE SECTIONS")
for r in measurements[::max(1, len(measurements)//8)]:
    print(
        f"Offset {r['height_from_hip_cm']:+.2f} cm | "
        f"+X perimeter {r['positive_perimeter_cm']:.2f} cm | "
        f"-X perimeter {r['negative_perimeter_cm']:.2f} cm"
    )

print(f"\nSaved: {OUTPUT}")
print("=" * 65)

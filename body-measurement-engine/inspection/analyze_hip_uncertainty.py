from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]

CSV = ROOT / "hip_consensus_candidates.csv"
NPZ = PROJECT / "body-measurement-engine" / "outputs" / "body_aligned_geometry.npz"

KNOWN_HEIGHT_CM = 170.0

df = pd.read_csv(CSV).sort_values("y").reset_index(drop=True)
data = np.load(NPZ)
vertices = data["vertices"]

mesh_height = float(np.ptp(vertices[:, 1]))
scale = KNOWN_HEIGHT_CM / mesh_height

df["perimeter_cm"] = df["perimeter"] * scale
df["width_cm"] = df["width"] * scale
df["depth_cm"] = df["depth"] * scale

print("\n" + "=" * 76)
print("HIP MEASUREMENT UNCERTAINTY ANALYSIS")
print("=" * 76)
print(f"Assumed height:           {KNOWN_HEIGHT_CM:.2f} cm")
print(f"Mesh height:              {mesh_height:.6f} units")
print(f"Calibration scale:        {scale:.4f} cm/unit")
print(f"Accepted planes:          {len(df)}")
print()

print("CANDIDATE PLANES")
print("-" * 76)
print(
    f"{'Y':>10} {'Score':>8} {'Perim cm':>11} "
    f"{'Width cm':>10} {'Depth cm':>10} {'Weight':>9}"
)

for _, r in df.iterrows():
    print(
        f"{r['y']:10.5f} "
        f"{r['total_score']:8.4f} "
        f"{r['perimeter_cm']:11.2f} "
        f"{r['width_cm']:10.2f} "
        f"{r['depth_cm']:10.2f} "
        f"{r['consensus_weight']:9.4f}"
    )

print("\nMEASUREMENT VARIATION ACROSS ACCEPTED PLANES")
print("-" * 76)

for column, label in [
    ("perimeter_cm", "Perimeter"),
    ("width_cm", "Width"),
    ("depth_cm", "Depth"),
]:
    values = df[column]
    print(
        f"{label:12s}: min={values.min():.2f} cm | "
        f"max={values.max():.2f} cm | "
        f"range={values.max() - values.min():.2f} cm"
    )

print(
    f"\nVertical candidate span: "
    f"{(df['y'].max() - df['y'].min()) * scale:.2f} cm"
)

print("\nINTERPRETATION")
print("-" * 76)

perimeter_range = df["perimeter_cm"].max() - df["perimeter_cm"].min()
vertical_span = (df["y"].max() - df["y"].min()) * scale

if vertical_span > 3.0:
    print("HIGH PLANE AMBIGUITY: candidates span more than 3 cm vertically.")
else:
    print("Candidate planes are concentrated within a 3 cm vertical band.")

if perimeter_range > 2.0:
    print("MEASUREMENT SENSITIVITY: perimeter changes by more than 2 cm.")
else:
    print("Perimeter variation across candidates is relatively small.")

print(
    "\nThese ranges describe sensitivity to plane selection, "
    "not total measurement error."
)
print("=" * 76)

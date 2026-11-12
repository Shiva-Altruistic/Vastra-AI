from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "hip_contour_identity.csv"

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

with SOURCE.open(newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("Contour identity CSV is empty.")

required = {
    "y", "perimeter", "width", "depth",
    "center_distance", "compactness", "area"
}
missing = required - set(rows[0])
if missing:
    raise ValueError(
        f"CSV is missing columns: {sorted(missing)}. "
        f"Available columns: {list(rows[0])}"
    )

for row in rows:
    for key in required:
        row[key] = float(row[key])

# At each Y level, select the candidate nearest the reference centre.
levels = sorted(set(row["y"] for row in rows))
selected = []

for y in levels:
    candidates = [r for r in rows if r["y"] == y]
    selected.append(min(candidates, key=lambda r: r["center_distance"]))

y = np.array([r["y"] for r in selected])
perimeter = np.array([r["perimeter"] for r in selected])
width = np.array([r["width"] for r in selected])
depth = np.array([r["depth"] for r in selected])
distance = np.array([r["center_distance"] for r in selected])
compactness = np.array([r["compactness"] for r in selected])
area = np.array([r["area"] for r in selected])

selected_y = -0.0658626
selected_idx = int(np.argmin(np.abs(y - selected_y)))

def variation(values):
    return float((values.max() - values.min()) / values.mean() * 100)

print("=" * 76)
print("HIP PROFILE CONTINUITY VALIDATION")
print("=" * 76)
print(f"Tracked sections: {len(selected)}")
print(f"Y range: {y.min():.6f} to {y.max():.6f}")
print(f"Maximum reference-centre distance: {distance.max():.6f}")
print()
print("PERIMETER")
print(f"  Range: {perimeter.min():.6f} - {perimeter.max():.6f}")
print(f"  Relative range: {variation(perimeter):.2f}%")
print()
print("WIDTH")
print(f"  Range: {width.min():.6f} - {width.max():.6f}")
print(f"  Relative range: {variation(width):.2f}%")
print()
print("DEPTH")
print(f"  Range: {depth.min():.6f} - {depth.max():.6f}")
print(f"  Relative range: {variation(depth):.2f}%")
print()
print("SELECTED REFERENCE PLANE")
print(f"  Y: {y[selected_idx]:.6f}")
print(f"  Perimeter: {perimeter[selected_idx]:.6f}")
print(f"  Width: {width[selected_idx]:.6f}")
print(f"  Depth: {depth[selected_idx]:.6f}")
print(f"  Area: {area[selected_idx]:.6f}")
print()
print("Interpretation: continuity relative to the reference contour only.")
print("This does not establish anatomical or clinical measurement accuracy.")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
plots = [
    (perimeter, "Perimeter", "Model units"),
    (width, "Width", "Model units"),
    (depth, "Depth", "Model units"),
    (compactness, "Compactness", "4πA / P²"),
]

for ax, (values, title, ylabel) in zip(axes.flat, plots):
    ax.plot(y, values, marker="o", markersize=3)
    ax.axvline(selected_y, linestyle="--", label="Selected plane")
    ax.set_title(title)
    ax.set_xlabel("Vertical coordinate Y")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Tracked Hip-Region Contour Profile")
fig.tight_layout()

output = BASE / "hip_profile_continuity.png"
fig.savefig(output, dpi=160)
print(f"\nSaved plot: {output}")
plt.show()

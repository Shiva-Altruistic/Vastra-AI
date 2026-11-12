from pathlib import Path
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "outputs/body_aligned_geometry.npz"
SELECTED = ROOT / "inspection/selected_hip_contour.npz"
OUTPUT = ROOT / "inspection/hip_plane_stability.csv"

with np.load(GEOMETRY) as data:
    vertices = np.asarray(data["vertices"], dtype=float)
    faces = np.asarray(data["faces"], dtype=np.int64)

with np.load(SELECTED) as data:
    contour = np.asarray(data["points_xz"], dtype=float)

if contour.ndim != 2 or contour.shape[1] != 2:
    raise ValueError(f"Unexpected contour shape: {contour.shape}")

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

selected_y = -0.0658625876903536
target_center = contour.mean(axis=0)

# Test 21 planes across +/- 1 cm in model-space units.
offsets = np.linspace(-0.01, 0.01, 21)
rows = []

def metrics(points):
    if len(points) < 4:
        return None

    if np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]

    if len(points) < 3:
        return None

    closed = np.vstack([points, points[0]])
    perimeter = np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()

    x, z = points[:, 0], points[:, 1]
    area = 0.5 * abs(
        np.dot(x, np.roll(z, -1))
        - np.dot(z, np.roll(x, -1))
    )

    width = np.ptp(x)
    depth = np.ptp(z)
    compactness = 4 * np.pi * area / (perimeter ** 2)

    return {
        "perimeter": float(perimeter),
        "area": float(area),
        "width": float(width),
        "depth": float(depth),
        "compactness": float(compactness),
        "center_x": float(np.mean(x)),
        "center_z": float(np.mean(z)),
    }

print("=" * 70)
print("HIP CROSS-SECTION STABILITY TEST")
print("=" * 70)
print(f"Selected plane Y: {selected_y:.6f}")
print(f"Testing offsets:  {offsets[0]:.3f} to {offsets[-1]:.3f}")
print(f"Target center:    {target_center}")

for offset in offsets:
    y = selected_y + offset

    section = mesh.section(
        plane_origin=[0.0, y, 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        rows.append({"y": y, "offset": offset, "contours": 0})
        continue

    candidates = []

    for path in section.discrete:
        points = np.asarray(path, dtype=float)

        if len(points) < 4:
            continue

        # Section coordinates are X,Y,Z. Measurement uses X,Z.
        xz = points[:, [0, 2]]
        result = metrics(xz)

        if result is None:
            continue

        center_distance = np.linalg.norm(
            np.array([result["center_x"], result["center_z"]])
            - target_center
        )

        result["center_distance"] = float(center_distance)
        candidates.append(result)

    if not candidates:
        rows.append({"y": y, "offset": offset, "contours": 0})
        continue

    # Follow the contour closest to the selected hip contour's center.
    chosen = min(
        candidates,
        key=lambda item: item["center_distance"]
    )

    rows.append({
        "y": float(y),
        "offset": float(offset),
        "contours": len(candidates),
        **chosen,
    })

valid = [r for r in rows if "perimeter" in r]

if not valid:
    raise RuntimeError("No valid contours found in stability range.")

with OUTPUT.open("w", newline="") as f:
    fields = sorted({key for row in rows for key in row})
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\nOFFSET       LOOPS   PERIMETER   WIDTH     DEPTH     COMPACTNESS")
for row in rows:
    if "perimeter" not in row:
        print(f"{row['offset']:+.4f}       {row['contours']}       NO VALID CONTOUR")
        continue

    print(
        f"{row['offset']:+.4f}       "
        f"{row['contours']:>2}      "
        f"{row['perimeter']:.5f}    "
        f"{row['width']:.5f}  "
        f"{row['depth']:.5f}  "
        f"{row['compactness']:.5f}"
    )

perimeters = np.array([r["perimeter"] for r in valid])
widths = np.array([r["width"] for r in valid])
depths = np.array([r["depth"] for r in valid])

print("\n" + "=" * 70)
print("STABILITY SUMMARY")
print("=" * 70)
print(f"Valid sections: {len(valid)}/{len(rows)}")
print(f"Perimeter range: {perimeters.min():.5f} - {perimeters.max():.5f}")
print(f"Perimeter variation: {(perimeters.max()-perimeters.min())/perimeters.mean()*100:.2f}%")
print(f"Width range: {widths.min():.5f} - {widths.max():.5f}")
print(f"Depth range: {depths.min():.5f} - {depths.max():.5f}")
print(f"CSV saved: {OUTPUT}")

print("\nThis evaluates geometric stability, not physical accuracy.")

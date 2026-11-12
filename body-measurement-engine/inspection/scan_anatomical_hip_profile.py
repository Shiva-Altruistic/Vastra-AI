from pathlib import Path
import csv

import numpy as np
import trimesh
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUTPUT = BASE.parent / "outputs" / "body_aligned_geometry.npz"

with np.load(OUTPUT) as data:
    vertices = np.asarray(data["vertices"], dtype=float)
    faces = np.asarray(data["faces"], dtype=np.int64)
    keypoints = np.asarray(data["aligned_keypoints"], dtype=float)

if keypoints.shape != (70, 3):
    raise ValueError(f"Expected 70 aligned keypoints, got {keypoints.shape}")

# MHR70: left hip = 9, right hip = 10.
hip_points = keypoints[[9, 10]]
hip_y = float(np.mean(hip_points[:, 1]))
hip_center = np.mean(hip_points[:, [0, 2]], axis=0)

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

def polygon_metrics(points):
    points = np.asarray(points, dtype=float)

    if len(points) < 4:
        return None

    xz = points[:, [0, 2]]

    # Remove consecutive duplicate points.
    keep = np.ones(len(xz), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(xz, axis=0), axis=1) > 1e-9
    xz = xz[keep]

    if len(xz) < 4:
        return None

    if np.linalg.norm(xz[0] - xz[-1]) > 1e-8:
        xz = np.vstack([xz, xz[0]])

    delta = np.diff(xz, axis=0)
    perimeter = float(np.linalg.norm(delta, axis=1).sum())

    x, z = xz[:-1, 0], xz[:-1, 1]
    area = abs(float(np.sum(
        x * np.roll(z, -1) - np.roll(x, -1) * z
    ))) / 2.0

    center = np.mean(xz[:-1], axis=0)

    if perimeter <= 0 or area <= 0:
        return None

    return {
        "perimeter": perimeter,
        "area": area,
        "width": float(np.ptp(xz[:, 0])),
        "depth": float(np.ptp(xz[:, 1])),
        "center_x": float(center[0]),
        "center_z": float(center[1]),
        "center_distance": float(np.linalg.norm(center - hip_center)),
        "compactness": float(4 * np.pi * area / perimeter**2),
        "points": xz,
    }

# Scan around the anatomical hip landmark height.
y_levels = np.linspace(hip_y + 0.10, hip_y - 0.15, 51)

records = []
selected_contours = []

for y in y_levels:
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        continue

    candidates = []

    for points in section.discrete:
        metrics = polygon_metrics(points)
        if metrics is None:
            continue

        # Ignore tiny mesh fragments.
        if metrics["area"] < 0.001:
            continue

        candidates.append(metrics)

    if not candidates:
        continue

    candidates.sort(key=lambda item: item["center_distance"])
    chosen = candidates[0]

    records.append({
        "y": float(y),
        "candidate_count": len(candidates),
        "perimeter": chosen["perimeter"],
        "area": chosen["area"],
        "width": chosen["width"],
        "depth": chosen["depth"],
        "center_distance": chosen["center_distance"],
        "compactness": chosen["compactness"],
    })

    selected_contours.append(chosen["points"])

if len(records) < 10:
    raise RuntimeError(
        f"Only {len(records)} usable sections found. "
        "Cannot establish a reliable profile."
    )

csv_path = BASE / "anatomical_hip_profile.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

perimeters = np.array([r["perimeter"] for r in records])
widths = np.array([r["width"] for r in records])
depths = np.array([r["depth"] for r in records])
distances = np.array([r["center_distance"] for r in records])
ys = np.array([r["y"] for r in records])

max_idx = int(np.argmax(perimeters))
min_distance_idx = int(np.argmin(distances))

print("=" * 76)
print("ANATOMICAL HIP-REGION PROFILE SCAN")
print("=" * 76)
print(f"Hip landmark Y: {hip_y:.6f}")
print(f"Hip landmark centre XZ: {hip_center}")
print(f"Usable sections: {len(records)}")
print(f"Y range: {ys.min():.6f} to {ys.max():.6f}")
print()
print("MAXIMUM CENTRAL-CONTOUR PERIMETER")
print(f"  Y: {ys[max_idx]:.6f}")
print(f"  Perimeter: {perimeters[max_idx]:.6f} model units")
print(f"  Width: {widths[max_idx]:.6f} model units")
print(f"  Depth: {depths[max_idx]:.6f} model units")
print(f"  Centre distance: {distances[max_idx]:.6f}")
print()
print("CLOSEST CONTOUR TO HIP LANDMARK CENTRE")
print(f"  Y: {ys[min_distance_idx]:.6f}")
print(f"  Perimeter: {perimeters[min_distance_idx]:.6f}")
print(f"  Centre distance: {distances[min_distance_idx]:.6f}")
print()
print("PROFILE SAMPLES")
for i in np.linspace(0, len(records) - 1, min(11, len(records)), dtype=int):
    r = records[i]
    print(
        f"Y={r['y']:.5f} | "
        f"P={r['perimeter']:.5f} | "
        f"W={r['width']:.5f} | "
        f"D={r['depth']:.5f} | "
        f"loops={r['candidate_count']}"
    )

print()
print("These are reconstructed-mesh dimensions, not validated body measurements.")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, values, title in [
    (axes[0], perimeters, "Perimeter"),
    (axes[1], widths, "Width"),
    (axes[2], depths, "Depth"),
]:
    ax.plot(values, ys, marker="o", markersize=3)
    ax.axhline(hip_y, linestyle="--", label="Hip landmark level")
    ax.set_title(title)
    ax.set_xlabel("Model units")
    ax.set_ylabel("Vertical coordinate Y")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.suptitle("Anatomical Hip-Region Cross-Section Profile")
fig.tight_layout()

plot_path = BASE / "anatomical_hip_profile.png"
fig.savefig(plot_path, dpi=160)
plt.close(fig)

print(f"\nCSV saved: {csv_path}")
print(f"Plot saved: {plot_path}")

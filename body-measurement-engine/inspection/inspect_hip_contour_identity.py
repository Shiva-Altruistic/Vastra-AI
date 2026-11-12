from pathlib import Path
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]

GEOMETRY = ROOT / "outputs/body_aligned_geometry.npz"
SELECTED = ROOT / "inspection/selected_hip_contour.npz"
OUTPUT = ROOT / "inspection/hip_contour_identity.csv"

with np.load(GEOMETRY) as data:
    vertices = np.asarray(data["vertices"], dtype=float)
    faces = np.asarray(data["faces"], dtype=np.int64)
    yaw = float(data["original_yaw_degrees"])
    rotation_center = np.asarray(data["rotation_center"], dtype=float)

with np.load(SELECTED) as data:
    reference = np.asarray(data["points_xz"], dtype=float)

if reference.ndim != 2 or reference.shape[1] != 2:
    raise ValueError(f"Unexpected reference contour shape: {reference.shape}")

# Transform the reference contour centre into the aligned frame.
angle = np.radians(yaw)
c, s = np.cos(angle), np.sin(angle)

reference_center = reference.mean(axis=0)
dx = reference_center[0] - rotation_center[0]
dz = reference_center[1] - rotation_center[2]

target_center = np.array([
    c * dx + s * dz,
    -s * dx + c * dz,
]) + np.array([rotation_center[0], rotation_center[2]])

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

selected_y = -0.0658625876903536
offsets = np.linspace(-0.01, 0.01, 21)

def calculate_metrics(points):
    if len(points) < 4:
        return None

    if np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]

    if len(points) < 3:
        return None

    closed = np.vstack([points, points[0]])
    perimeter = np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()

    x = points[:, 0]
    z = points[:, 1]

    area = 0.5 * abs(
        np.dot(x, np.roll(z, -1))
        - np.dot(z, np.roll(x, -1))
    )

    center = points.mean(axis=0)

    return {
        "perimeter": float(perimeter),
        "area": float(area),
        "width": float(np.ptp(x)),
        "depth": float(np.ptp(z)),
        "center_x": float(center[0]),
        "center_z": float(center[1]),
        "compactness": float(4 * np.pi * area / perimeter**2),
        "center_distance": float(np.linalg.norm(center - target_center)),
        "point_count": int(len(points)),
    }

rows = []

print("=" * 100)
print("HIP CONTOUR IDENTITY ANALYSIS")
print("=" * 100)
print(f"Yaw correction: {yaw:.4f} degrees")
print(f"Reference centre in aligned frame: {target_center}")
print(f"Testing around Y={selected_y:.6f}")

for offset in offsets:
    y = selected_y + offset

    section = mesh.section(
        plane_origin=[0.0, y, 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        print(f"\nY={y:.6f}: No section")
        continue

    candidates = []

    for loop_id, path in enumerate(section.discrete):
        points = np.asarray(path, dtype=float)
        result = calculate_metrics(points[:, [0, 2]])

        if result is None:
            continue

        result["y"] = float(y)
        result["offset"] = float(offset)
        result["loop_id"] = loop_id
        candidates.append(result)

    candidates.sort(key=lambda item: item["center_distance"])

    print(f"\nY={y:.6f} | loops={len(candidates)}")

    for rank, candidate in enumerate(candidates, start=1):
        candidate["rank_by_center_distance"] = rank
        rows.append(candidate)

        print(
            f"  #{rank} loop={candidate['loop_id']} "
            f"distance={candidate['center_distance']:.5f} "
            f"P={candidate['perimeter']:.5f} "
            f"A={candidate['area']:.5f} "
            f"W={candidate['width']:.5f} "
            f"D={candidate['depth']:.5f} "
            f"compactness={candidate['compactness']:.5f}"
        )

if not rows:
    raise RuntimeError("No valid contours found.")

fields = [
    "y", "offset", "loop_id", "rank_by_center_distance",
    "center_distance", "perimeter", "area", "width", "depth",
    "compactness", "center_x", "center_z", "point_count",
]

with OUTPUT.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print("\n" + "=" * 100)
print(f"Total candidate contours: {len(rows)}")
print(f"Saved detailed analysis: {OUTPUT}")
print("All candidates are retained; no anatomical identity is assumed.")

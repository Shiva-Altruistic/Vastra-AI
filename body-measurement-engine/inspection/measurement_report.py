from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

GEOMETRY_FILE = ROOT / "outputs/body_aligned_geometry.npz"
CONTOUR_FILE = ROOT / "inspection/selected_hip_contour.npz"
REPORT_FILE = ROOT / "inspection/measurement_report.csv"


def load_inputs():
    with np.load(GEOMETRY_FILE) as data:
        vertices = np.asarray(data["vertices"], dtype=np.float64)
        yaw = float(data["original_yaw_degrees"])
        center = np.asarray(data["rotation_center"], dtype=np.float64)

    with np.load(CONTOUR_FILE) as data:
        candidates = []

        for key in data.files:
            arr = np.asarray(data[key])

            if arr.ndim == 2 and arr.shape[0] >= 10:
                if arr.shape[1] in (2, 3):
                    candidates.append((key, arr.copy()))

    if not candidates:
        raise ValueError("No valid contour array found.")

    contour_name, contour = max(
        candidates,
        key=lambda item: item[1].shape[0]
    )

    if contour.shape[1] == 3:
        contour_xz = contour[:, [0, 2]]
    else:
        contour_xz = contour[:, :2]

    return vertices, contour_xz, yaw, center, contour_name


def align_contour(points, yaw_degrees, center):
    angle = np.radians(yaw_degrees)
    c = np.cos(angle)
    s = np.sin(angle)

    x = points[:, 0] - center[0]
    z = points[:, 1] - center[2]

    aligned_x = c * x + s * z
    aligned_z = -s * x + c * z

    return np.column_stack((aligned_x, aligned_z))


def polygon_metrics(points):
    if len(points) < 3:
        raise ValueError("Contour requires at least three points.")

    if np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]

    closed = np.vstack((points, points[0]))
    edges = np.diff(closed, axis=0)

    perimeter = float(np.linalg.norm(edges, axis=1).sum())

    area = 0.5 * abs(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    )

    width = float(np.ptp(points[:, 0]))
    depth = float(np.ptp(points[:, 1]))

    return perimeter, area, width, depth


def main():
    vertices, contour, yaw, center, contour_name = load_inputs()

    if not np.isfinite(vertices).all():
        raise ValueError("Invalid mesh vertices.")

    if not np.isfinite(contour).all():
        raise ValueError("Invalid contour points.")

    mesh_height = float(
        vertices[:, 1].max() - vertices[:, 1].min()
    )

    if mesh_height <= 0:
        raise ValueError("Invalid mesh height.")

    print("=" * 64)
    print("AVATAR MEASUREMENT CALIBRATION")
    print("=" * 64)
    print(f"Mesh vertical extent: {mesh_height:.6f} model units")
    print(f"Body yaw correction:  {yaw:.3f} degrees")
    print(f"Contour source:       {contour_name}")

    height = float(
        input("\nEnter person's measured height in cm: ").strip()
    )

    if not np.isfinite(height) or not 100 <= height <= 250:
        raise ValueError("Height must be between 100 and 250 cm.")

    scale = height / mesh_height

    aligned_contour = align_contour(contour, yaw, center)

    perimeter, area, width, depth = polygon_metrics(
        aligned_contour
    )

    results = {
        "known_height_cm": height,
        "mesh_height_units": mesh_height,
        "scale_cm_per_unit": scale,
        "body_yaw_degrees": yaw,
        "hip_contour_perimeter_cm": perimeter * scale,
        "hip_contour_width_cm": width * scale,
        "hip_contour_depth_cm": depth * scale,
        "hip_contour_area_cm2": area * scale**2,
    }

    print("\n" + "=" * 64)
    print("CANONICAL BODY-FRAME MEASUREMENTS")
    print("=" * 64)

    for name, value in results.items():
        print(f"{name:32s}: {value:.3f}")

    with REPORT_FILE.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["measurement", "value"])
        writer.writerows(results.items())

    print(f"\nSaved report: {REPORT_FILE}")
    print("\nThese are reconstructed-mesh estimates, not")
    print("validated physical body measurements.")


if __name__ == "__main__":
    main()

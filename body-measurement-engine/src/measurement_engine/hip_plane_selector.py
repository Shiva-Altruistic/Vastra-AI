from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class HipPlaneCandidate:
    y: float
    perimeter: float
    width: float
    depth: float
    area: float
    compactness: float
    center_distance: float
    width_score: float
    proximity_score: float
    shape_score: float
    stability_score: float
    total_score: float
    confidence: float


def polygon_metrics(points):
    """Calculate geometric metrics for a closed XZ contour."""
    points = np.asarray(points, dtype=float)[:, [0, 2]]

    if len(points) < 4:
        return None

    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])

    open_points = points[:-1]
    edges = np.diff(points, axis=0)

    perimeter = float(np.linalg.norm(edges, axis=1).sum())

    x = points[:, 0]
    z = points[:, 1]
    area = abs(float(
        np.sum(x[:-1] * z[1:] - x[1:] * z[:-1])
    )) / 2.0

    if perimeter <= 0 or area <= 0:
        return None

    width = float(np.ptp(open_points[:, 0]))
    depth = float(np.ptp(open_points[:, 1]))
    center = open_points.mean(axis=0)

    compactness = float(
        np.clip(4.0 * np.pi * area / (perimeter ** 2), 0.0, 1.0)
    )

    return {
        "perimeter": perimeter,
        "width": width,
        "depth": depth,
        "area": area,
        "compactness": compactness,
        "center": center,
    }


def extract_central_contour(mesh, y, hip_center, min_area=0.001):
    """Select the substantial section loop nearest the hip landmark centre."""
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        return None

    candidates = []

    for loop in section.discrete:
        metrics = polygon_metrics(loop)

        if metrics is None or metrics["area"] < min_area:
            continue

        distance = float(
            np.linalg.norm(metrics["center"] - hip_center)
        )

        candidates.append((distance, metrics))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    distance, metrics = candidates[0]

    return distance, metrics


def calculate_stability(rows, index):
    """Estimate local vertical-profile smoothness from neighbouring slices."""
    if index == 0 or index == len(rows) - 1:
        return 0.5

    previous = rows[index - 1]
    current = rows[index]
    following = rows[index + 1]

    def relative_second_difference(key):
        a = previous[key]
        b = current[key]
        c = following[key]
        scale = max(abs(b), 1e-6)
        return abs(a - 2.0 * b + c) / scale

    perimeter_change = relative_second_difference("perimeter")
    width_change = relative_second_difference("width")
    depth_change = relative_second_difference("depth")

    variation = (
        0.40 * perimeter_change
        + 0.40 * width_change
        + 0.20 * depth_change
    )

    return float(np.exp(-8.0 * variation))


def select_hip_plane(npz_path, output_dir):
    data = np.load(npz_path)

    required = {"vertices", "faces", "aligned_keypoints"}
    missing = required.difference(data.files)

    if missing:
        raise ValueError(f"Missing NPZ fields: {sorted(missing)}")

    vertices = np.asarray(data["vertices"], dtype=float)
    faces = np.asarray(data["faces"], dtype=np.int64)
    keypoints = np.asarray(data["aligned_keypoints"], dtype=float)

    if keypoints.shape != (70, 3):
        raise ValueError(
            f"Expected aligned_keypoints shape (70, 3), got {keypoints.shape}"
        )

    hip_points = keypoints[[9, 10]]
    hip_y = float(hip_points[:, 1].mean())
    hip_center = hip_points[:, [0, 2]].mean(axis=0)

    # Observed scan shows the lower leg-transition region beginning
    # around hip_y - 0.065 to -0.080 model units.
    # Keep the candidate search above that transition.
    lower_limit = hip_y - 0.065
    upper_limit = hip_y + 0.025

    y_levels = np.linspace(lower_limit, upper_limit, 91)

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    rows = []

    for y in y_levels:
        result = extract_central_contour(mesh, y, hip_center)

        if result is None:
            continue

        distance, metrics = result

        rows.append({
            "y": float(y),
            "perimeter": metrics["perimeter"],
            "width": metrics["width"],
            "depth": metrics["depth"],
            "area": metrics["area"],
            "compactness": metrics["compactness"],
            "center_distance": distance,
        })

    if len(rows) < 7:
        raise RuntimeError(
            f"Only {len(rows)} usable sections. "
            "Cannot reliably rank hip planes."
        )

    widths = np.array([r["width"] for r in rows])
    compactness_values = np.array([r["compactness"] for r in rows])
    distances = np.array([r["center_distance"] for r in rows])

    max_width = max(float(widths.max()), 1e-8)
    max_compactness = max(float(compactness_values.max()), 1e-8)

    for i, row in enumerate(rows):
        # Width score rewards sections near the maximum width,
        # without selecting a plane solely by maximum perimeter.
        width_score = float(np.clip(row["width"] / max_width, 0, 1))

        # Landmark proximity is a continuous geometric score.
        proximity_score = float(
            np.exp(-row["center_distance"] / 0.03)
        )

        # Compactness penalizes highly indented or fragmented contours.
        shape_score = float(
            np.clip(row["compactness"] / max_compactness, 0, 1)
        )

        stability_score = calculate_stability(rows, i)

        total = (
            0.30 * proximity_score
            + 0.25 * width_score
            + 0.20 * shape_score
            + 0.25 * stability_score
        )

        row["width_score"] = width_score
        row["proximity_score"] = proximity_score
        row["shape_score"] = shape_score
        row["stability_score"] = stability_score
        row["total_score"] = float(total)
        row["confidence"] = float(total * 100.0)

    ranked = sorted(
        rows,
        key=lambda row: row["total_score"],
        reverse=True,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import csv

    csv_path = output_dir / "hip_plane_candidates.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(ranked)

    selected = ranked[0]

    # Diagnostic plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.array([r["y"] for r in rows])
    perimeter = np.array([r["perimeter"] for r in rows])
    width = np.array([r["width"] for r in rows])
    depth = np.array([r["depth"] for r in rows])
    score = np.array([r["total_score"] for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    plots = [
        (axes[0, 0], perimeter, "Perimeter", "Model units"),
        (axes[0, 1], width, "Width", "Model units"),
        (axes[1, 0], depth, "Depth", "Model units"),
        (axes[1, 1], score, "Combined selection score", "Score"),
    ]

    for ax, values, title, ylabel in plots:
        ax.plot(y, values, linewidth=2)
        ax.axvline(
            selected["y"],
            linestyle="--",
            label="Selected plane",
        )
        ax.axvline(
            hip_y,
            linestyle=":",
            label="Hip landmark level",
        )
        ax.set_title(title)
        ax.set_xlabel("Y (model units)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Hip-plane candidate evaluation")
    fig.tight_layout()

    plot_path = output_dir / "hip_plane_selection.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 68)
    print("HIP-PLANE SELECTION")
    print("=" * 68)
    print(f"Hip landmark Y:           {hip_y:.6f}")
    print(f"Search range:             {lower_limit:.6f} to {upper_limit:.6f}")
    print(f"Usable sections:          {len(rows)}")
    print()
    print("SELECTED CANDIDATE")
    print(f"Y:                        {selected['y']:.6f}")
    print(f"Perimeter:                {selected['perimeter']:.6f} model units")
    print(f"Width:                    {selected['width']:.6f} model units")
    print(f"Depth:                    {selected['depth']:.6f} model units")
    print(f"Area:                     {selected['area']:.6f} model units²")
    print(f"Centre distance:          {selected['center_distance']:.6f}")
    print(f"Width score:              {selected['width_score']:.4f}")
    print(f"Landmark proximity:       {selected['proximity_score']:.4f}")
    print(f"Contour shape:            {selected['shape_score']:.4f}")
    print(f"Profile stability:        {selected['stability_score']:.4f}")
    print(f"Combined score:           {selected['total_score']:.4f}")
    print(f"Heuristic confidence:     {selected['confidence']:.1f}/100")
    print()
    print("TOP FIVE CANDIDATES")

    for i, row in enumerate(ranked[:5], start=1):
        print(
            f"{i}. Y={row['y']:.6f} | "
            f"P={row['perimeter']:.5f} | "
            f"W={row['width']:.5f} | "
            f"D={row['depth']:.5f} | "
            f"score={row['total_score']:.4f}"
        )

    print()
    print(f"CSV:  {csv_path}")
    print(f"Plot: {plot_path}")
    print("=" * 68)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[3]

    npz_path = (
        project_root
        / "body-measurement-engine"
        / "outputs"
        / "body_aligned_geometry.npz"
    )

    output_dir = (
        project_root
        / "body-measurement-engine"
        / "inspection"
    )

    select_hip_plane(npz_path, output_dir)

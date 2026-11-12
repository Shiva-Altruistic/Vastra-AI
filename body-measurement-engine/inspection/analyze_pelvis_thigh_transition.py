from pathlib import Path
import csv

import numpy as np
import trimesh
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]

INPUT = (
    PROJECT
    / "body-measurement-engine"
    / "outputs"
    / "body_aligned_geometry.npz"
)

OUTPUT_DIR = ROOT
SUMMARY_CSV = OUTPUT_DIR / "pelvis_thigh_transition.csv"
LOOPS_CSV = OUTPUT_DIR / "pelvis_thigh_all_contours.csv"
PLOT = OUTPUT_DIR / "pelvis_thigh_transition.png"

# Scan from above the hip landmark to well below the previously
# observed upper-thigh split.
SCAN_ABOVE = 0.05
SCAN_BELOW = 0.20
NUMBER_OF_LEVELS = 101

MIN_LOOP_AREA = 0.001
MIN_THIGH_AREA = 0.008
MIN_THIGH_SEPARATION = 0.10
MAX_THIGH_Z_OFFSET = 0.18
MAX_THIGH_AREA_RATIO = 0.80


def polygon_metrics(loop):
    points = np.asarray(loop, dtype=float)[:, [0, 2]]

    if len(points) < 4:
        return None

    if not np.allclose(points[0], points[-1]):
        points = np.vstack([points, points[0]])

    open_points = points[:-1]

    edges = np.diff(points, axis=0)
    perimeter = float(np.linalg.norm(edges, axis=1).sum())

    x = points[:, 0]
    z = points[:, 1]

    signed_area = 0.5 * np.sum(
        x[:-1] * z[1:] - x[1:] * z[:-1]
    )
    area = abs(float(signed_area))

    if perimeter <= 0 or area <= 0:
        return None

    width = float(np.ptp(open_points[:, 0]))
    depth = float(np.ptp(open_points[:, 1]))
    center = open_points.mean(axis=0)

    compactness = float(
        np.clip(4.0 * np.pi * area / perimeter**2, 0.0, 1.0)
    )

    return {
        "perimeter": perimeter,
        "area": area,
        "width": width,
        "depth": depth,
        "center_x": float(center[0]),
        "center_z": float(center[1]),
        "compactness": compactness,
    }


def extract_section(mesh, y):
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        return []

    results = []

    for loop_index, loop in enumerate(section.discrete):
        metrics = polygon_metrics(loop)

        if metrics is None or metrics["area"] < MIN_LOOP_AREA:
            continue

        metrics["loop_index"] = loop_index
        results.append(metrics)

    return results


def detect_thigh_pair(loops, hip_center):
    """
    Identify a plausible left/right pair of substantial contours.

    This is a geometric candidate detector, not an anatomical classifier.
    """
    candidates = [
        loop for loop in loops
        if loop["area"] >= MIN_THIGH_AREA
        and abs(loop["center_z"] - hip_center[1]) <= MAX_THIGH_Z_OFFSET
    ]

    left = [
        loop for loop in candidates
        if loop["center_x"] < hip_center[0]
    ]
    right = [
        loop for loop in candidates
        if loop["center_x"] > hip_center[0]
    ]

    pairs = []

    for a in left:
        for b in right:
            separation = abs(b["center_x"] - a["center_x"])
            area_ratio = min(a["area"], b["area"]) / max(a["area"], b["area"])

            if separation < MIN_THIGH_SEPARATION:
                continue

            if area_ratio < MAX_THIGH_AREA_RATIO:
                continue

            # Prefer larger, more balanced loops with reasonable separation.
            score = (
                0.45 * min(a["area"], b["area"])
                + 0.35 * max(a["area"], b["area"])
                + 0.20 * area_ratio
            )

            pairs.append((score, a, b, separation, area_ratio))

    if not pairs:
        return None

    pairs.sort(key=lambda item: item[0], reverse=True)
    _, left_loop, right_loop, separation, area_ratio = pairs[0]

    return {
        "left": left_loop,
        "right": right_loop,
        "separation": float(separation),
        "area_ratio": float(area_ratio),
    }


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Geometry file not found: {INPUT}")

    data = np.load(INPUT)

    required = {"vertices", "faces", "aligned_keypoints"}
    missing = required.difference(data.files)

    if missing:
        raise ValueError(f"Missing NPZ fields: {sorted(missing)}")

    vertices = np.asarray(data["vertices"], dtype=np.float64)
    faces = np.asarray(data["faces"], dtype=np.int64)
    keypoints = np.asarray(data["aligned_keypoints"], dtype=np.float64)

    if keypoints.shape != (70, 3):
        raise ValueError(
            f"Expected aligned_keypoints shape (70, 3), got {keypoints.shape}"
        )

    hip_points = keypoints[[9, 10]]
    hip_y = float(hip_points[:, 1].mean())
    hip_center = hip_points[:, [0, 2]].mean(axis=0)

    y_levels = np.linspace(
        hip_y + SCAN_ABOVE,
        hip_y - SCAN_BELOW,
        NUMBER_OF_LEVELS,
    )

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    summary_rows = []
    loop_rows = []

    for y in y_levels:
        loops = extract_section(mesh, y)

        # The central candidate is the loop whose centroid is nearest
        # to the midpoint of the two hip landmarks.
        central_candidates = sorted(
            loops,
            key=lambda loop: np.hypot(
                loop["center_x"] - hip_center[0],
                loop["center_z"] - hip_center[1],
            ),
        )

        central = central_candidates[0] if central_candidates else None

        if central is not None:
            central_distance = float(np.hypot(
                central["center_x"] - hip_center[0],
                central["center_z"] - hip_center[1],
            ))
        else:
            central_distance = np.nan

        thigh_pair = detect_thigh_pair(loops, hip_center)

        pair_detected = thigh_pair is not None

        row = {
            "y": float(y),
            "offset_from_hip_cm_model_units": float(y - hip_y),
            "loop_count": len(loops),
            "central_perimeter": central["perimeter"] if central else np.nan,
            "central_width": central["width"] if central else np.nan,
            "central_depth": central["depth"] if central else np.nan,
            "central_area": central["area"] if central else np.nan,
            "central_compactness": central["compactness"] if central else np.nan,
            "central_center_distance": central_distance,
            "thigh_pair_detected": pair_detected,
            "thigh_separation": (
                thigh_pair["separation"] if pair_detected else np.nan
            ),
            "thigh_area_ratio": (
                thigh_pair["area_ratio"] if pair_detected else np.nan
            ),
            "left_thigh_area": (
                thigh_pair["left"]["area"] if pair_detected else np.nan
            ),
            "right_thigh_area": (
                thigh_pair["right"]["area"] if pair_detected else np.nan
            ),
            "left_thigh_center_x": (
                thigh_pair["left"]["center_x"] if pair_detected else np.nan
            ),
            "right_thigh_center_x": (
                thigh_pair["right"]["center_x"] if pair_detected else np.nan
            ),
        }

        summary_rows.append(row)

        for loop in loops:
            loop_rows.append({
                "y": float(y),
                **loop,
            })

    # Identify first detected pair while scanning downwards.
    # Require persistence over multiple consecutive slices to reduce
    # false positives from a single noisy cross-section.
    pair_flags = np.array([
        row["thigh_pair_detected"] for row in summary_rows
    ], dtype=bool)

    persistent_start = None
    persistence_count = 3

    for i in range(len(pair_flags) - persistence_count + 1):
        if np.all(pair_flags[i:i + persistence_count]):
            persistent_start = i
            break

    for row in summary_rows:
        row["persistent_thigh_transition"] = False

    if persistent_start is not None:
        for row in summary_rows[persistent_start:]:
            row["persistent_thigh_transition"] = True

    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with LOOPS_CSV.open("w", newline="") as f:
        fields = [
            "y", "loop_index", "perimeter", "area",
            "width", "depth", "center_x", "center_z",
            "compactness",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(loop_rows)

    # Plot all section-level indicators.
    ys = np.array([r["y"] for r in summary_rows])
    loop_counts = np.array([r["loop_count"] for r in summary_rows])
    central_width = np.array([r["central_width"] for r in summary_rows])
    central_perimeter = np.array([
        r["central_perimeter"] for r in summary_rows
    ])
    separations = np.array([
        r["thigh_separation"] for r in summary_rows
    ])

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)

    axes[0].plot(ys, loop_counts, marker=".", markersize=3)
    axes[0].set_ylabel("Contour loops")
    axes[0].set_title("Cross-section topology")

    axes[1].plot(ys, central_perimeter)
    axes[1].set_ylabel("Perimeter\n(model units)")
    axes[1].set_title("Nearest central contour")

    axes[2].plot(ys, central_width)
    axes[2].set_ylabel("Width\n(model units)")
    axes[2].set_title("Central contour width")

    axes[3].plot(ys, separations, marker=".", markersize=3)
    axes[3].set_ylabel("Left-right\nseparation")
    axes[3].set_xlabel("Vertical position Y (model units)")
    axes[3].set_title("Candidate thigh-pair separation")

    if persistent_start is not None:
        transition_y = ys[persistent_start]

        for ax in axes:
            ax.axvline(
                transition_y,
                linestyle="--",
                label="Persistent pair detection",
            )
            ax.legend()

    for ax in axes:
        ax.axvline(
            hip_y,
            linestyle=":",
            label="Hip landmark level",
        )
        ax.grid(True, alpha=0.3)

    fig.suptitle("Pelvis-to-upper-thigh transition analysis")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 72)
    print("PELVIS-TO-UPPER-THIGH TRANSITION ANALYSIS")
    print("=" * 72)
    print(f"Hip landmark Y:             {hip_y:.6f}")
    print(f"Hip centre XZ:              {hip_center}")
    print(f"Scanned levels:             {len(summary_rows)}")
    print(f"Usable contour records:     {len(loop_rows)}")
    print(
        f"Scan range:                 "
        f"{ys.min():.6f} to {ys.max():.6f}"
    )

    if persistent_start is not None:
        transition = summary_rows[persistent_start]
        print("\nPERSISTENT THIGH-PAIR DETECTION")
        print(f"First Y:                    {transition['y']:.6f}")
        print(
            f"Offset from hip landmark:  "
            f"{(transition['y'] - hip_y):.6f} model units"
        )
        print(
            f"Pair separation:            "
            f"{transition['thigh_separation']:.6f}"
        )
        print(
            f"Area ratio:                 "
            f"{transition['thigh_area_ratio']:.4f}"
        )
    else:
        print("\nNo persistent left/right thigh pair detected.")
        print("Do not interpret this as proof that no anatomical split exists.")

    print("\nPROFILE SAMPLES")

    sample_indices = np.linspace(
        0,
        len(summary_rows) - 1,
        11,
        dtype=int,
    )

    for i in sample_indices:
        r = summary_rows[i]
        print(
            f"Y={r['y']:.5f} | "
            f"loops={r['loop_count']:2d} | "
            f"central P={r['central_perimeter']:.5f} | "
            f"central W={r['central_width']:.5f} | "
            f"pair={r['thigh_pair_detected']} | "
            f"separation={r['thigh_separation']}"
        )

    print("\nSAVED FILES")
    print(SUMMARY_CSV)
    print(LOOPS_CSV)
    print(PLOT)
    print("=" * 72)


if __name__ == "__main__":
    main()

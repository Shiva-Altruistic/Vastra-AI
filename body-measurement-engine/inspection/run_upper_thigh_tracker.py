import csv
import sys
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.upper_thigh_tracker import track_upper_thighs


BASE = ROOT / "body-measurement-engine"
INPUT = BASE / "outputs" / "body_aligned_geometry.npz"
OUTPUT = BASE / "inspection" / "upper_thigh_tracked_measurements.csv"

KNOWN_HEIGHT_CM = 175.0
SCAN_UPPER_OFFSET_CM = 9.0
SCAN_LOWER_OFFSET_CM = 20.0
SAMPLE_SPACING_CM = 0.10


def main():
    data = np.load(INPUT)

    vertices = np.asarray(data["vertices"], dtype=float)
    faces = np.asarray(data["faces"], dtype=np.int64)
    keypoints = np.asarray(data["aligned_keypoints"], dtype=float)

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    mesh_height = float(np.ptp(vertices[:, 1]))
    scale = KNOWN_HEIGHT_CM / mesh_height

    hip_points = keypoints[[9, 10]]
    hip_center_xz = np.mean(hip_points[:, [0, 2]], axis=0)
    hip_y = float(np.mean(hip_points[:, 1]))

    upper_y = hip_y - SCAN_UPPER_OFFSET_CM / scale
    lower_y = hip_y - SCAN_LOWER_OFFSET_CM / scale

    step = SAMPLE_SPACING_CM / scale
    y_levels = np.arange(upper_y, lower_y - step * 0.5, -step)

    result = track_upper_thighs(
        mesh=mesh,
        hip_center_xz=hip_center_xz,
        y_levels=y_levels,
    )

    sections = result["sections"]

    if not sections:
        raise RuntimeError(
            "No bilateral thigh contours detected. "
            "Check the mesh and scan range."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "y_model_units",
        "offset_from_hip_cm",
        "positive_loop_index",
        "negative_loop_index",
        "positive_perimeter_cm",
        "negative_perimeter_cm",
        "positive_width_cm",
        "negative_width_cm",
        "positive_depth_cm",
        "negative_depth_cm",
        "positive_area_cm2",
        "negative_area_cm2",
        "pair_separation_cm",
        "area_ratio",
        "tracking_score",
    ]

    with OUTPUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for section in sections:
            writer.writerow({
                "y_model_units": section.y,
                "offset_from_hip_cm": (section.y - hip_y) * scale,
                "positive_loop_index": section.positive_loop_index,
                "negative_loop_index": section.negative_loop_index,
                "positive_perimeter_cm": section.positive_perimeter * scale,
                "negative_perimeter_cm": section.negative_perimeter * scale,
                "positive_width_cm": section.positive_width * scale,
                "negative_width_cm": section.negative_width * scale,
                "positive_depth_cm": section.positive_depth * scale,
                "negative_depth_cm": section.negative_depth * scale,
                "positive_area_cm2": section.positive_area * scale**2,
                "negative_area_cm2": section.negative_area * scale**2,
                "pair_separation_cm": section.pair_separation * scale,
                "area_ratio": section.area_ratio,
                "tracking_score": section.tracking_score,
            })

    print("=" * 72)
    print("REUSABLE UPPER-THIGH TRACKING")
    print("=" * 72)
    print(f"Height calibration:       {KNOWN_HEIGHT_CM:.2f} cm")
    print(f"Mesh height:              {mesh_height:.6f} units")
    print(f"Scale:                    {scale:.4f} cm/unit")
    print(f"Sample spacing:           {SAMPLE_SPACING_CM:.3f} cm")
    print(f"Tracked sections:          {len(sections)}")

    print(
        "First detected pair:     "
        f"{(sections[0].y - hip_y) * scale:.3f} cm"
    )

    if result["persistent_onset_y"] is not None:
        print(
            "Persistent pair onset:   "
            f"{(result['persistent_onset_y'] - hip_y) * scale:.3f} cm"
        )
    else:
        print("Persistent pair onset:   Not established")

    print("\nFIRST FIVE SECTIONS")
    for section in sections[:5]:
        offset = (section.y - hip_y) * scale
        print(
            f"Offset {offset:8.3f} cm | "
            f"+X {section.positive_perimeter * scale:6.2f} cm | "
            f"-X {section.negative_perimeter * scale:6.2f} cm | "
            f"ratio {section.area_ratio:.3f} | "
            f"score {section.tracking_score:.3f}"
        )

    print("\nLAST FIVE SECTIONS")
    for section in sections[-5:]:
        offset = (section.y - hip_y) * scale
        print(
            f"Offset {offset:8.3f} cm | "
            f"+X {section.positive_perimeter * scale:6.2f} cm | "
            f"-X {section.negative_perimeter * scale:6.2f} cm | "
            f"ratio {section.area_ratio:.3f} | "
            f"score {section.tracking_score:.3f}"
        )

    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


LIMBS = {
    "right_upper_arm": (5, 7),
    "left_upper_arm": (6, 8),
    "right_forearm": (7, 62),
    "left_forearm": (8, 41),
    "right_calf": (11, 13),
    "left_calf": (12, 14),
}


def _basis(normal):
    normal = np.asarray(normal, dtype=float)
    normal /= np.linalg.norm(normal)

    ref = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(normal, ref)) > 0.90:
        ref = np.array([1.0, 0.0, 0.0])

    u = np.cross(normal, ref)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    return u, v


def _polygon_metrics(points, origin, u, v):
    points = np.asarray(points, dtype=float)
    if len(points) < 4:
        return None

    if np.linalg.norm(points[0] - points[-1]) > 1e-7:
        points = np.vstack([points, points[0]])

    perimeter = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    rel = points[:-1] - origin
    x = rel @ u
    y = rel @ v

    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    signed_area = 0.5 * cross.sum()
    area = abs(float(signed_area))

    if area < 1e-8:
        return None

    centroid_x = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * signed_area)
    centroid_y = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * signed_area)
    centroid = origin + centroid_x * u + centroid_y * v

    width = float(x.max() - x.min())
    depth = float(y.max() - y.min())

    return {
        "perimeter_units": perimeter,
        "area_units2": area,
        "width_units": width,
        "depth_units": depth,
        "centroid": centroid.tolist(),
    }


def _extract_loops(mesh, origin, normal):
    section = mesh.section(
        plane_origin=np.asarray(origin, dtype=float),
        plane_normal=np.asarray(normal, dtype=float),
    )
    if section is None:
        return []

    u, v = _basis(normal)
    loops = []

    for points in section.discrete:
        metrics = _polygon_metrics(points, origin, u, v)
        if metrics is None:
            continue

        center = np.asarray(metrics["centroid"])
        metrics["center_distance_units"] = float(
            np.linalg.norm(center - origin)
        )
        loops.append(metrics)

    return loops


def track_limb_profiles(
    mesh,
    keypoints,
    scale_cm_per_unit,
    fractions=None,
    max_center_distance_cm=7.0,
    min_perimeter_cm=8.0,
    max_perimeter_cm=100.0,
):
    """
    Scan limb cross-sections perpendicular to each keypoint-defined limb axis.

    Keypoint coordinates must already be transformed into exported mesh space.
    Fractions exclude joint-adjacent regions where contours commonly merge.
    """
    keypoints = np.asarray(keypoints, dtype=float)

    if keypoints.ndim != 2 or keypoints.shape[1] != 3:
        raise ValueError("keypoints must have shape (N, 3)")

    if fractions is None:
        fractions = np.linspace(0.18, 0.82, 33)

    rows = []
    summary = {}

    for limb_name, (start_idx, end_idx) in LIMBS.items():
        start = keypoints[start_idx]
        end = keypoints[end_idx]
        axis = end - start
        length = float(np.linalg.norm(axis))

        if length < 1e-6:
            summary[limb_name] = {
                "status": "INVALID_LANDMARK_AXIS",
                "sections": 0,
            }
            continue

        normal = axis / length
        limb_rows = []
        previous_perimeter = None

        for fraction in fractions:
            origin = start + float(fraction) * axis
            loops = _extract_loops(mesh, origin, normal)

            candidates = []
            for loop in loops:
                center_distance_cm = (
                    loop["center_distance_units"] * scale_cm_per_unit
                )
                perimeter_cm = (
                    loop["perimeter_units"] * scale_cm_per_unit
                )

                if center_distance_cm > max_center_distance_cm:
                    continue
                if not min_perimeter_cm <= perimeter_cm <= max_perimeter_cm:
                    continue

                loop = dict(loop)
                loop["center_distance_cm"] = center_distance_cm
                loop["perimeter_cm"] = perimeter_cm
                candidates.append(loop)

            if not candidates:
                row = {
                    "limb": limb_name,
                    "fraction": float(fraction),
                    "status": "NO_VALID_CONTOUR",
                    "perimeter_cm": None,
                    "width_cm": None,
                    "depth_cm": None,
                    "area_cm2": None,
                    "center_distance_cm": None,
                    "continuity_delta_cm": None,
                    "loop_count": len(loops),
                }
                limb_rows.append(row)
                rows.append(row)
                continue

            candidates.sort(
                key=lambda item: (
                    item["center_distance_cm"],
                    -item["perimeter_cm"],
                )
            )
            selected = candidates[0]

            perimeter = selected["perimeter_cm"]
            continuity_delta = (
                None if previous_perimeter is None
                else abs(perimeter - previous_perimeter)
            )

            # A large sudden change is flagged rather than silently accepted.
            status = "GEOMETRIC_SECTION"
            if continuity_delta is not None and continuity_delta > 5.0:
                status = "CONTINUITY_WARNING"
            else:
                previous_perimeter = perimeter

            row = {
                "limb": limb_name,
                "fraction": float(fraction),
                "status": status,
                "perimeter_cm": perimeter,
                "width_cm": selected["width_units"] * scale_cm_per_unit,
                "depth_cm": selected["depth_units"] * scale_cm_per_unit,
                "area_cm2": selected["area_units2"] * scale_cm_per_unit**2,
                "center_distance_cm": selected["center_distance_cm"],
                "continuity_delta_cm": continuity_delta,
                "loop_count": len(loops),
            }
            limb_rows.append(row)
            rows.append(row)

        accepted = [
            row for row in limb_rows
            if row["status"] == "GEOMETRIC_SECTION"
        ]

        summary[limb_name] = {
            "status": (
                "GEOMETRIC_PROFILE_AVAILABLE"
                if len(accepted) >= 5
                else "INSUFFICIENT_VALID_SECTIONS"
            ),
            "landmark_axis_length_cm": length * scale_cm_per_unit,
            "sampled_sections": len(limb_rows),
            "accepted_sections": len(accepted),
            "mean_perimeter_cm": (
                float(np.mean([r["perimeter_cm"] for r in accepted]))
                if accepted else None
            ),
            "min_perimeter_cm": (
                float(min(r["perimeter_cm"] for r in accepted))
                if accepted else None
            ),
            "max_perimeter_cm": (
                float(max(r["perimeter_cm"] for r in accepted))
                if accepted else None
            ),
            "sections": limb_rows,
            "anatomical_validation": "NOT_TAPE_VALIDATED",
        }

    return {"limbs": summary, "rows": rows}


def save_limb_profiles(result, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "limb_profiles.json"
    csv_path = output_dir / "limb_profiles.csv"

    with json_path.open("w") as f:
        json.dump(result, f, indent=2)

    rows = result["rows"]
    fieldnames = [
        "limb", "fraction", "status", "perimeter_cm",
        "width_cm", "depth_cm", "area_cm2",
        "center_distance_cm", "continuity_delta_cm", "loop_count",
    ]

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path

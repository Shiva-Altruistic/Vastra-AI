from dataclasses import dataclass
import numpy as np
import trimesh


@dataclass
class TorsoContour:
    y: float
    points_xz: np.ndarray
    perimeter: float
    area: float
    width: float
    depth: float
    center_x: float
    center_z: float
    confidence: float
    contour_count: int


def _polygon_metrics(points):
    """Calculate closed-loop perimeter and area in the X-Z plane."""
    points = np.asarray(points, dtype=np.float64)[:, [0, 2]]

    if len(points) < 3 or not np.isfinite(points).all():
        return None

    # Remove a repeated closing point, if present.
    if np.linalg.norm(points[0] - points[-1]) < 1e-8:
        points = points[:-1]

    if len(points) < 3:
        return None

    closed = np.vstack((points, points[0]))
    perimeter = float(
        np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()
    )

    x = points[:, 0]
    z = points[:, 1]

    signed_area = 0.5 * np.sum(
        x * np.roll(z, -1) - np.roll(x, -1) * z
    )
    area = float(abs(signed_area))

    if perimeter <= 1e-8 or area <= 1e-10:
        return None

    return {
        "points": points,
        "perimeter": perimeter,
        "area": area,
        "width": float(np.ptp(x)),
        "depth": float(np.ptp(z)),
        "center_x": float(np.mean(x)),
        "center_z": float(np.mean(z)),
    }


def _interpolate_body_center(y, shoulder_center, hip_center):
    """Interpolate the body centre between shoulder and hip landmarks."""
    shoulder_y = shoulder_center[0]
    hip_y = hip_center[0]

    denominator = shoulder_y - hip_y
    if abs(denominator) < 1e-8:
        raise ValueError("Shoulder and hip heights are too close.")

    t = (shoulder_y - y) / denominator

    center_x = (
        shoulder_center[1] * (1.0 - t) + hip_center[1] * t
    )
    center_z = (
        shoulder_center[2] * (1.0 - t) + hip_center[2] * t
    )

    return float(center_x), float(center_z)


def extract_torso_contour(
    mesh,
    y,
    shoulder_center,
    hip_center,
    min_area=0.003,
    max_center_distance=0.22,
):
    """
    Extract the most likely torso contour from a horizontal mesh section.

    shoulder_center and hip_center are tuples:
        (landmark_y, center_x, center_z)

    Returns TorsoContour, or None if the section is ambiguous or invalid.
    """
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        return None

    candidates = []

    for contour in section.discrete:
        metrics = _polygon_metrics(contour)

        if metrics is None or metrics["area"] < min_area:
            continue

        candidates.append(metrics)

    if not candidates:
        return None

    expected_x, expected_z = _interpolate_body_center(
        float(y), shoulder_center, hip_center
    )

    # Reject contours too far from the interpolated torso centre.
    for item in candidates:
        dx = item["center_x"] - expected_x
        dz = item["center_z"] - expected_z
        item["center_distance"] = float(np.hypot(dx, dz))

    central = [
        item for item in candidates
        if item["center_distance"] <= max_center_distance
    ]

    if not central:
        return None

    # Prefer a large contour near the expected body centre.
    # The area term prevents small arm loops from winning.
    for item in central:
        distance_score = max(
            0.0,
            1.0 - item["center_distance"] / max_center_distance
        )
        item["score"] = item["area"] * (0.5 + 0.5 * distance_score)

    central.sort(key=lambda item: item["score"], reverse=True)
    best = central[0]

    # Confidence is a heuristic based on separation from the next
    # candidate and proximity to the expected torso centre.
    if len(central) == 1:
        separation_score = 0.65
    else:
        second_score = central[1]["score"]
        separation_score = float(
            np.clip(
                (best["score"] - second_score)
                / max(best["score"], 1e-12),
                0.0,
                1.0,
            )
        )

    proximity_score = max(
        0.0,
        1.0 - best["center_distance"] / max_center_distance
    )

    confidence = float(
        np.clip(
            0.65 * separation_score + 0.35 * proximity_score,
            0.0,
            1.0,
        )
    )

    return TorsoContour(
        y=float(y),
        points_xz=best["points"],
        perimeter=best["perimeter"],
        area=best["area"],
        width=best["width"],
        depth=best["depth"],
        center_x=best["center_x"],
        center_z=best["center_z"],
        confidence=confidence,
        contour_count=len(candidates),
    )

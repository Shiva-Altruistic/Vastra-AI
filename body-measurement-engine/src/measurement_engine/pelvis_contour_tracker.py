from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class ContourCandidate:
    y: float
    points_xz: np.ndarray
    area: float
    perimeter: float
    width: float
    depth: float
    center_x: float
    center_z: float


@dataclass
class TrackedSection:
    candidate: ContourCandidate
    tracking_score: float
    status: str


def polygon_metrics(points):
    points = np.asarray(points, dtype=float)

    if len(points) < 4:
        return None

    if np.allclose(points[0], points[-1]):
        points = points[:-1]

    if len(points) < 3:
        return None

    closed = np.vstack([points, points[0]])
    perimeter = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())

    x = points[:, 0]
    z = points[:, 1]

    area = 0.5 * abs(
        np.dot(x, np.roll(z, -1)) -
        np.dot(z, np.roll(x, -1))
    )

    if area <= 1e-8 or perimeter <= 1e-8:
        return None

    return {
        "points_xz": points,
        "area": area,
        "perimeter": perimeter,
        "width": float(x.max() - x.min()),
        "depth": float(z.max() - z.min()),
        "center_x": float(x.mean()),
        "center_z": float(z.mean()),
    }


def get_section_candidates(mesh, y, min_area=0.0005):
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        return []

    candidates = []

    for contour in section.discrete:
        metrics = polygon_metrics(contour[:, [0, 2]])

        if metrics is None or metrics["area"] < min_area:
            continue

        candidates.append(
            ContourCandidate(y=float(y), **metrics)
        )

    return sorted(candidates, key=lambda item: item.area, reverse=True)


def candidate_score(candidate, previous):
    """
    Lower score is better.
    Combines centroid movement and relative shape changes.
    """

    center_distance = np.hypot(
        candidate.center_x - previous.center_x,
        candidate.center_z - previous.center_z,
    )

    area_change = abs(
        np.log(max(candidate.area, 1e-9) /
               max(previous.area, 1e-9))
    )

    perimeter_change = abs(
        np.log(max(candidate.perimeter, 1e-9) /
               max(previous.perimeter, 1e-9))
    )

    width_change = abs(
        np.log(max(candidate.width, 1e-9) /
               max(previous.width, 1e-9))
    )

    depth_change = abs(
        np.log(max(candidate.depth, 1e-9) /
               max(previous.depth, 1e-9))
    )

    return (
        4.0 * center_distance
        + 0.35 * area_change
        + 0.30 * perimeter_change
        + 0.20 * width_change
        + 0.20 * depth_change
    )


def detect_leg_split(candidates, previous):
    """
    Detect a likely pelvis-to-two-leg topology transition.
    Requires two substantial, spatially separated loops.
    """

    if previous is None or len(candidates) < 2:
        return False

    substantial = [
        c for c in candidates
        if c.area >= previous.area * 0.25
    ]

    if len(substantial) < 2:
        return False

    first, second = substantial[:2]

    separation = np.hypot(
        first.center_x - second.center_x,
        first.center_z - second.center_z,
    )

    combined_area_ratio = (
        first.area + second.area
    ) / max(previous.area, 1e-9)

    return (
        separation > 0.10
        and 0.65 <= combined_area_ratio <= 1.35
    )


def track_pelvis_contours(
    mesh,
    y_levels,
    min_area=0.0005,
    max_center_jump=0.12,
):
    """
    Track one central pelvis contour from top to bottom.
    Stops when the tracked pelvis contour separates into two legs.
    """

    tracked = []
    previous = None
    split_y = None
    termination = "Y_RANGE_COMPLETED"

    for y in y_levels:
        candidates = get_section_candidates(
            mesh, y, min_area=min_area
        )

        if not candidates:
            termination = "NO_CONTOUR"
            break

        if previous is None:
            # Initial seed: largest central body contour.
            selected = candidates[0]
            tracked.append(
                TrackedSection(selected, 0.0, "SEED")
            )
            previous = selected
            continue

        if detect_leg_split(candidates, previous):
            split_y = float(y)
            termination = "LEG_SPLIT_DETECTED"
            break

        ranked = sorted(
            (
                (candidate_score(c, previous), c)
                for c in candidates
            ),
            key=lambda item: item[0],
        )

        score, selected = ranked[0]

        center_jump = np.hypot(
            selected.center_x - previous.center_x,
            selected.center_z - previous.center_z,
        )

        if center_jump > max_center_jump:
            termination = "TRACKING_DISCONTINUITY"
            break

        tracked.append(
            TrackedSection(selected, score, "TRACKED")
        )
        previous = selected

    return tracked, split_y, termination

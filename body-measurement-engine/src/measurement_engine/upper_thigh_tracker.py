from dataclasses import dataclass

import numpy as np


@dataclass
class ThighSection:
    y: float
    positive_loop_index: int
    negative_loop_index: int
    positive_area: float
    negative_area: float
    positive_perimeter: float
    negative_perimeter: float
    positive_width: float
    negative_width: float
    positive_depth: float
    negative_depth: float
    positive_center: tuple
    negative_center: tuple
    pair_separation: float
    area_ratio: float
    tracking_score: float


def polygon_metrics(points):
    points = np.asarray(points, dtype=float)[:, [0, 2]]

    if len(points) < 4:
        return None

    if np.linalg.norm(points[0] - points[-1]) > 1e-8:
        points = np.vstack([points, points[0]])

    x = points[:, 0]
    z = points[:, 1]

    cross = x[:-1] * z[1:] - x[1:] * z[:-1]
    signed_area = 0.5 * np.sum(cross)
    area = abs(signed_area)

    if area < 1e-8 or abs(signed_area) < 1e-12:
        return None

    perimeter = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()

    cx = np.sum((x[:-1] + x[1:]) * cross) / (6.0 * signed_area)
    cz = np.sum((z[:-1] + z[1:]) * cross) / (6.0 * signed_area)

    return {
        "area": float(area),
        "perimeter": float(perimeter),
        "width": float(np.ptp(x)),
        "depth": float(np.ptp(z)),
        "center": np.array([cx, cz], dtype=float),
    }


def _get_candidates(mesh, y, min_area):
    section = mesh.section(
        plane_origin=[0.0, float(y), 0.0],
        plane_normal=[0.0, 1.0, 0.0],
    )

    if section is None:
        return []

    candidates = []

    for index, points in enumerate(section.discrete):
        metrics = polygon_metrics(points)

        if metrics is None or metrics["area"] < min_area:
            continue

        candidates.append({"index": index, **metrics})

    return candidates


def _pair_candidates(
    candidates,
    hip_center_xz,
    min_separation,
    max_z_distance,
    min_area_ratio,
):
    hip_x, hip_z = hip_center_xz
    positive, negative = [], []

    for candidate in candidates:
        cx, cz = candidate["center"]

        if abs(cz - hip_z) > max_z_distance:
            continue

        if cx > hip_x:
            positive.append(candidate)
        elif cx < hip_x:
            negative.append(candidate)

    pairs = []

    for p in positive:
        for n in negative:
            separation = float(p["center"][0] - n["center"][0])

            if separation < min_separation:
                continue

            ratio = min(p["area"], n["area"]) / max(
                p["area"], n["area"]
            )

            if ratio < min_area_ratio:
                continue

            pairs.append({
                "positive": p,
                "negative": n,
                "separation": separation,
                "area_ratio": float(ratio),
            })

    return pairs


def _pair_score(pair, previous):
    p = pair["positive"]
    n = pair["negative"]

    balance = pair["area_ratio"]

    if previous is None:
        return float(balance)

    p_distance = np.linalg.norm(
        p["center"] - previous["positive"]["center"]
    )
    n_distance = np.linalg.norm(
        n["center"] - previous["negative"]["center"]
    )

    continuity = np.exp(-(p_distance + n_distance) / 0.06)

    p_area_change = abs(np.log(
        max(p["area"], 1e-9) /
        max(previous["positive"]["area"], 1e-9)
    ))
    n_area_change = abs(np.log(
        max(n["area"], 1e-9) /
        max(previous["negative"]["area"], 1e-9)
    ))

    area_continuity = np.exp(-(p_area_change + n_area_change))

    return float(
        0.55 * continuity
        + 0.25 * area_continuity
        + 0.20 * balance
    )


def track_upper_thighs(
    mesh,
    hip_center_xz,
    y_levels,
    min_area=0.008,
    min_separation=0.10,
    max_z_distance=0.18,
    min_area_ratio=0.80,
    persistent_levels=3,
):
    hip_center_xz = np.asarray(hip_center_xz, dtype=float)

    if hip_center_xz.shape != (2,):
        raise ValueError("hip_center_xz must be [x, z].")

    y_levels = np.asarray(y_levels, dtype=float)

    if len(y_levels) == 0:
        raise ValueError("y_levels cannot be empty.")

    results = []
    previous = None
    consecutive_detections = 0
    persistent_onset_y = None
    first_detection_y = None

    for y in y_levels:
        candidates = _get_candidates(mesh, y, min_area)

        pairs = _pair_candidates(
            candidates,
            hip_center_xz,
            min_separation,
            max_z_distance,
            min_area_ratio,
        )

        if not pairs:
            consecutive_detections = 0
            previous = None
            continue

        ranked = sorted(
            pairs,
            key=lambda pair: _pair_score(pair, previous),
            reverse=True,
        )

        selected = ranked[0]
        p = selected["positive"]
        n = selected["negative"]
        score = _pair_score(selected, previous)

        if first_detection_y is None:
            first_detection_y = float(y)

        consecutive_detections += 1

        if (
            persistent_onset_y is None
            and consecutive_detections >= persistent_levels
        ):
            persistent_onset_y = float(
                y_levels[np.where(y_levels == y)[0][0]
                         - persistent_levels + 1]
            )

        results.append(
            ThighSection(
                y=float(y),
                positive_loop_index=int(p["index"]),
                negative_loop_index=int(n["index"]),
                positive_area=p["area"],
                negative_area=n["area"],
                positive_perimeter=p["perimeter"],
                negative_perimeter=n["perimeter"],
                positive_width=p["width"],
                negative_width=n["width"],
                positive_depth=p["depth"],
                negative_depth=n["depth"],
                positive_center=tuple(p["center"]),
                negative_center=tuple(n["center"]),
                pair_separation=selected["separation"],
                area_ratio=selected["area_ratio"],
                tracking_score=score,
            )
        )

        previous = selected

    return {
        "sections": results,
        "first_detected_y": first_detection_y,
        "persistent_onset_y": persistent_onset_y,
        "detected_section_count": len(results),
    }

import numpy as np
from measurement_engine.cross_section_engine import extract_cross_sections


def calibrate_chest_plane(
    mesh,
    hip,
    shoulder,
    chest_height_above_hip_cm,
    scale_cm_per_unit,
    search_radius_cm=0.5,
    sample_step_cm=0.1,
    expected_loop_count=3,
    max_center_distance_cm=4.0,
    max_perimeter_step_cm=2.5,
):
    hip = np.asarray(hip, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)

    if scale_cm_per_unit <= 0:
        raise ValueError("scale_cm_per_unit must be positive.")

    vertical_span = shoulder[1] - hip[1]
    if vertical_span <= 0:
        raise ValueError("Shoulder must be above hip.")

    target_y = hip[1] + chest_height_above_hip_cm / scale_cm_per_unit
    target_fraction = (target_y - hip[1]) / vertical_span

    if not 0 < target_fraction < 1:
        raise ValueError("Chest height is outside the hip-shoulder span.")

    offsets_cm = np.arange(
        -search_radius_cm,
        search_radius_cm + sample_step_cm * 0.5,
        sample_step_cm,
    )

    samples = []

    for offset_cm in offsets_cm:
        plane_y = target_y + offset_cm / scale_cm_per_unit

        # Follow the interpolated hip-to-shoulder centreline in X, Y and Z.
        fraction = (plane_y - hip[1]) / vertical_span
        origin = hip + fraction * (shoulder - hip)

        sections = extract_cross_sections(
            mesh,
            plane_origin=origin,
            plane_normal=np.array([0.0, 1.0, 0.0]),
        )

        candidates = []

        for section in sections:
            points = np.asarray(section.points, dtype=float)
            centroid = points.mean(axis=0)

            distance_cm = (
                np.linalg.norm(centroid[[0, 2]] - origin[[0, 2]])
                * scale_cm_per_unit
            )

            candidates.append((distance_cm, section))

        candidates.sort(key=lambda item: item[0])

        if not candidates:
            samples.append({
                "offset_cm": float(offset_cm),
                "loop_count": 0,
                "valid": False,
                "reason": "NO_CLOSED_CONTOUR",
            })
            continue

        distance_cm, section = candidates[0]

        reasons = []

        if len(sections) != expected_loop_count:
            reasons.append("TOPOLOGY_CHANGE")

        if distance_cm > max_center_distance_cm:
            reasons.append("CENTRELINE_DEVIATION")

        # Store only JSON-serializable values.
        samples.append({
            "offset_cm": float(offset_cm),
            "loop_count": int(len(sections)),
            "valid": not reasons,
            "reason": "+".join(reasons) if reasons else "GEOMETRY_VALID",
            "centre_distance_cm": float(distance_cm),
            "perimeter_cm": float(section.perimeter * scale_cm_per_unit),
            "area_cm2": float(section.area * scale_cm_per_unit**2),
            "width_cm": float(section.width * scale_cm_per_unit),
            "depth_cm": float(section.depth * scale_cm_per_unit),
        })

    valid_samples = [s for s in samples if s["valid"]]

    if not valid_samples:
        return {
            "status": "REJECTED_NO_VALID_TORSO_CONTOUR",
            "measurement_type": "TORSO_CROSS_SECTION_PERIMETER",
            "anatomical_validation": "NOT_TAPE_VALIDATED",
            "target_height_above_hip_cm": float(chest_height_above_hip_cm),
            "samples": samples,
        }

    selected = min(valid_samples, key=lambda s: abs(s["offset_cm"]))

    nearby = [
        s for s in valid_samples
        if abs(s["offset_cm"] - selected["offset_cm"])
        <= sample_step_cm * 1.1
    ]

    perimeters = [s["perimeter_cm"] for s in nearby]
    local_spread = max(perimeters) - min(perimeters) if len(perimeters) > 1 else 0.0

    if local_spread > max_perimeter_step_cm:
        status = "REJECTED_LOCAL_GEOMETRIC_INSTABILITY"
    elif abs(selected["offset_cm"]) > sample_step_cm:
        status = "VALID_NEARBY_PLANE_ONLY"
    else:
        status = "GEOMETRY_VALID_UNCALIBRATED"

    return {
        "status": status,
        "measurement_type": "TORSO_CROSS_SECTION_PERIMETER",
        "anatomical_validation": "NOT_TAPE_VALIDATED",
        "target_height_above_hip_cm": float(chest_height_above_hip_cm),
        "selected_offset_cm": float(selected["offset_cm"]),
        "selected_height_above_hip_cm": float(
            chest_height_above_hip_cm + selected["offset_cm"]
        ),
        "perimeter_cm": float(selected["perimeter_cm"]),
        "width_cm": float(selected["width_cm"]),
        "depth_cm": float(selected["depth_cm"]),
        "area_cm2": float(selected["area_cm2"]),
        "centre_distance_cm": float(selected["centre_distance_cm"]),
        "local_perimeter_spread_cm": float(local_spread),
        "samples": samples,
    }

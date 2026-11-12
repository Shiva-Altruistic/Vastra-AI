import numpy as np

from measurement_engine.cross_section_engine import extract_cross_sections


def track_upper_torso_profile(
    mesh,
    hip,
    shoulder,
    scale_cm_per_unit,
    fractions=None,
    expected_loop_count=3,
    max_center_distance_cm=4.0,
    max_perimeter_step_cm=2.5,
):
    """
    Extract and validate isolated upper-torso cross-sections.

    Returns one dictionary per sampled level. A section is accepted only
    when loop topology, centreline distance and perimeter continuity pass.

    Scores are not probabilities or measurement-accuracy estimates.
    """

    if fractions is None:
        fractions = np.round(np.arange(0.680, 0.798, 0.001), 3)

    hip = np.asarray(hip, dtype=float)
    shoulder = np.asarray(shoulder, dtype=float)

    if shoulder[1] <= hip[1]:
        raise ValueError("Shoulder must be above hip in the mesh coordinate system.")

    results = []
    previous_accepted_perimeter = None

    for fraction in fractions:
        origin = hip + float(fraction) * (shoulder - hip)

        sections = extract_cross_sections(
            mesh,
            plane_origin=origin,
            plane_normal=np.array([0.0, 1.0, 0.0]),
        )

        candidates = []

        for section in sections:
            points = np.asarray(section.points, dtype=float)
            centroid = points.mean(axis=0)

            centre_distance = (
                np.linalg.norm(centroid[[0, 2]] - origin[[0, 2]])
                * scale_cm_per_unit
            )

            candidates.append({
                "section": section,
                "centroid": centroid,
                "centre_distance_cm": float(centre_distance),
            })

        candidates.sort(key=lambda item: item["centre_distance_cm"])

        if not candidates:
            results.append({
                "fraction": float(fraction),
                "loop_count": 0,
                "status": "NO_CLOSED_CONTOUR",
            })
            continue

        selected = candidates[0]
        section = selected["section"]

        perimeter = float(section.perimeter * scale_cm_per_unit)
        perimeter_step = (
            abs(perimeter - previous_accepted_perimeter)
            if previous_accepted_perimeter is not None
            else None
        )

        reasons = []

        if len(sections) != expected_loop_count:
            reasons.append("TOPOLOGY_CHANGE")

        if selected["centre_distance_cm"] > max_center_distance_cm:
            reasons.append("CENTRELINE_DEVIATION")

        if (
            perimeter_step is not None
            and perimeter_step > max_perimeter_step_cm
        ):
            reasons.append("PERIMETER_DISCONTINUITY")

        accepted = not reasons

        result = {
            "fraction": float(fraction),
            "plane_y": float(origin[1]),
            "loop_count": len(sections),
            "perimeter_cm": perimeter,
            "area_cm2": float(section.area * scale_cm_per_unit**2),
            "width_cm": float(section.width * scale_cm_per_unit),
            "depth_cm": float(section.depth * scale_cm_per_unit),
            "centre_distance_cm": selected["centre_distance_cm"],
            "perimeter_step_cm": perimeter_step,
            "status": (
                "ACCEPTED_GEOMETRIC_PROFILE"
                if accepted
                else "+".join(reasons)
            ),
        }

        results.append(result)

        if accepted:
            previous_accepted_perimeter = perimeter

    return results

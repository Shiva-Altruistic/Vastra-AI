from dataclasses import dataclass
import numpy as np


@dataclass
class ContourTrackResult:
    fraction: float
    offset_cm: float
    selected_rank: int
    perimeter_cm: float
    area_cm2: float
    width_cm: float
    depth_cm: float
    centre_distance_cm: float
    continuity_score: float
    status: str


def track_central_contours(
    scans,
    fractions,
    hip_center,
    shoulder_center,
    scale_cm_per_unit,
    max_center_distance_cm=8.0,
    max_perimeter_change=0.15,
    max_depth_change=0.12,
):
    """
    Track the central torso contour through parallel horizontal slices.

    Candidates are selected using centreline proximity and continuity.
    Abrupt geometric changes are flagged rather than accepted silently.
    """
    hip_center = np.asarray(hip_center, dtype=float)
    shoulder_center = np.asarray(shoulder_center, dtype=float)

    previous = None
    results = []

    for fraction, scan in zip(fractions, scans):
        expected = hip_center + fraction * (shoulder_center - hip_center)
        candidates = scan["sections"]

        evaluated = []

        for rank, section in enumerate(candidates, start=1):
            centre_distance = (
                np.linalg.norm(section.centroid[[0, 2]] - expected[[0, 2]])
                * scale_cm_per_unit
            )

            if centre_distance > max_center_distance_cm:
                continue

            perimeter = section.perimeter * scale_cm_per_unit
            depth = section.depth * scale_cm_per_unit
            width = section.width * scale_cm_per_unit
            area = section.area * scale_cm_per_unit ** 2

            continuity = 1.0
            perimeter_change = 0.0
            depth_change = 0.0
            movement_cm = 0.0

            if previous is not None:
                perimeter_change = abs(
                    perimeter - previous["perimeter"]
                ) / max(previous["perimeter"], 1e-8)

                depth_change = abs(
                    depth - previous["depth"]
                ) / max(previous["depth"], 1e-8)

                movement_cm = (
                    np.linalg.norm(
                        section.centroid[[0, 2]] -
                        previous["centroid"][[0, 2]]
                    ) * scale_cm_per_unit
                )

                continuity = max(
                    0.0,
                    1.0
                    - 0.45 * min(perimeter_change, 1.0)
                    - 0.25 * min(depth_change, 1.0)
                    - 0.30 * min(movement_cm / 10.0, 1.0),
                )

            # Lower is better: prioritize centreline and temporal continuity.
            cost = (
                centre_distance / max_center_distance_cm
                + (1.0 - continuity)
            )

            evaluated.append({
                "rank": rank,
                "section": section,
                "perimeter": perimeter,
                "area": area,
                "width": width,
                "depth": depth,
                "centre_distance": centre_distance,
                "continuity": continuity,
                "perimeter_change": perimeter_change,
                "depth_change": depth_change,
                "movement": movement_cm,
                "cost": cost,
            })

        if not evaluated:
            results.append(
                ContourTrackResult(
                    fraction=float(fraction),
                    offset_cm=float(scan["offset"] * scale_cm_per_unit),
                    selected_rank=0,
                    perimeter_cm=0.0,
                    area_cm2=0.0,
                    width_cm=0.0,
                    depth_cm=0.0,
                    centre_distance_cm=0.0,
                    continuity_score=0.0,
                    status="NO_CENTRAL_CONTOUR",
                )
            )
            continue

        best = min(evaluated, key=lambda item: item["cost"])

        status = "TRACKED"

        if previous is not None:
            if (
                best["perimeter_change"] > max_perimeter_change
                or best["depth_change"] > max_depth_change
                or best["movement"] > 5.0
            ):
                status = "AMBIGUOUS_TOPOLOGY_CHANGE"

        if len(candidates) == 1 and status == "TRACKED":
            status = "SINGLE_CONTOUR_REQUIRES_REVIEW"

        result = ContourTrackResult(
            fraction=float(fraction),
            offset_cm=float(scan["offset"] * scale_cm_per_unit),
            selected_rank=int(best["rank"]),
            perimeter_cm=float(best["perimeter"]),
            area_cm2=float(best["area"]),
            width_cm=float(best["width"]),
            depth_cm=float(best["depth"]),
            centre_distance_cm=float(best["centre_distance"]),
            continuity_score=float(best["continuity"]),
            status=status,
        )
        results.append(result)

        # Do not carry an ambiguous contour forward as trusted history.
        if status == "TRACKED":
            previous = {
                "perimeter": best["perimeter"],
                "depth": best["depth"],
                "centroid": best["section"].centroid.copy(),
            }

    return results

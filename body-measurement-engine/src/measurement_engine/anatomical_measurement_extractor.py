"""Extract standardized-position geometric measurements from limb profiles."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


LIMB_GROUPS = {
    "upper_arm": ("right_upper_arm", "left_upper_arm"),
    "forearm": ("right_forearm", "left_forearm"),
    "calf": ("right_calf", "left_calf"),
}

VALID_STATUS = "GEOMETRIC_SECTION"


def _valid_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    valid = []

    for row in rows:
        if row.get("status") != VALID_STATUS:
            continue

        perimeter = row.get("perimeter_cm")
        fraction = row.get("fraction")

        if perimeter is None or fraction is None:
            continue

        if perimeter <= 0:
            continue

        valid.append(row)

    return sorted(valid, key=lambda row: float(row["fraction"]))


def _interpolate_at_fraction(
    rows: list[dict[str, Any]],
    target: float = 0.50,
    max_gap: float = 0.041,
) -> dict[str, Any]:
    """Linearly interpolate a profile at a requested limb-axis fraction."""

    lower = None
    upper = None

    for row in rows:
        fraction = float(row["fraction"])

        if fraction <= target:
            lower = row

        if fraction >= target:
            upper = row
            break

    if lower is None or upper is None:
        return {
            "status": "UNAVAILABLE_OUTSIDE_VALID_PROFILE",
            "target_fraction": target,
        }

    low_f = float(lower["fraction"])
    high_f = float(upper["fraction"])

    if lower is upper:
        return {
            "status": "GEOMETRIC_ESTIMATE",
            "target_fraction": target,
            "perimeter_cm": float(lower["perimeter_cm"]),
            "width_cm": lower.get("width_cm"),
            "depth_cm": lower.get("depth_cm"),
            "area_cm2": lower.get("area_cm2"),
            "source_fractions": [low_f],
        }

    gap = high_f - low_f

    if gap > max_gap:
        return {
            "status": "REJECTED_PROFILE_GAP",
            "target_fraction": target,
            "bracketing_gap": gap,
            "source_fractions": [low_f, high_f],
        }

    alpha = (target - low_f) / gap

    def interpolate(field: str):
        a = lower.get(field)
        b = upper.get(field)

        if a is None or b is None:
            return None

        return float(a) + alpha * (float(b) - float(a))

    return {
        "status": "GEOMETRIC_ESTIMATE",
        "target_fraction": target,
        "perimeter_cm": interpolate("perimeter_cm"),
        "width_cm": interpolate("width_cm"),
        "depth_cm": interpolate("depth_cm"),
        "area_cm2": interpolate("area_cm2"),
        "source_fractions": [low_f, high_f],
    }


def _maximum_girth(
    rows: list[dict[str, Any]],
    min_fraction: float = 0.20,
    max_fraction: float = 0.80,
) -> dict[str, Any]:
    candidates = [
        row for row in rows
        if min_fraction <= float(row["fraction"]) <= max_fraction
    ]

    if not candidates:
        return {
            "status": "NO_VALID_INTERIOR_SECTIONS",
            "search_range": [min_fraction, max_fraction],
        }

    maximum = max(
        candidates,
        key=lambda row: float(row["perimeter_cm"]),
    )

    return {
        "status": "GEOMETRIC_ESTIMATE",
        "scope": "MAXIMUM_OBSERVED_WITHIN_INTERIOR_RANGE",
        "search_range": [min_fraction, max_fraction],
        "perimeter_cm": float(maximum["perimeter_cm"]),
        "fraction": float(maximum["fraction"]),
        "width_cm": maximum.get("width_cm"),
        "depth_cm": maximum.get("depth_cm"),
        "area_cm2": maximum.get("area_cm2"),
    }


def _measurement_for_limb(
    limb_name: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    valid = _valid_rows(rows)

    result = {
        "limb": limb_name,
        "valid_sections": len(valid),
        "sampled_sections": len(rows),
        "anatomical_validation": "NOT_TAPE_VALIDATED",
    }

    if not valid:
        result["status"] = "NO_VALID_PROFILE"
        return result

    result["profile_range"] = {
        "start_fraction": float(valid[0]["fraction"]),
        "end_fraction": float(valid[-1]["fraction"]),
        "minimum_perimeter_cm": min(
            float(row["perimeter_cm"]) for row in valid
        ),
        "maximum_perimeter_cm": max(
            float(row["perimeter_cm"]) for row in valid
        ),
    }

    if limb_name.endswith("upper_arm"):
        result["midpoint_girth"] = _interpolate_at_fraction(valid, 0.50)

    elif limb_name.endswith("forearm"):
        result["midpoint_girth"] = _interpolate_at_fraction(valid, 0.50)
        result["maximum_observed_girth"] = _maximum_girth(valid)

    elif limb_name.endswith("calf"):
        result["maximum_observed_girth"] = _maximum_girth(valid)

    result["status"] = "GEOMETRIC_PROFILE_AVAILABLE"
    return result


def _bilateral_comparison(
    right: dict[str, Any],
    left: dict[str, Any],
    measurement_key: str,
) -> dict[str, Any]:
    right_value = right.get(measurement_key, {}).get("perimeter_cm")
    left_value = left.get(measurement_key, {}).get("perimeter_cm")

    if right_value is None or left_value is None:
        return {"status": "COMPARISON_UNAVAILABLE"}

    mean_value = (right_value + left_value) / 2.0
    difference = abs(right_value - left_value)

    return {
        "status": "GEOMETRIC_COMPARISON",
        "right_cm": right_value,
        "left_cm": left_value,
        "absolute_difference_cm": difference,
        "percentage_difference": (
            difference / mean_value * 100.0 if mean_value else None
        ),
    }


def extract_anatomical_measurements(
    profile_data: dict[str, Any],
) -> dict[str, Any]:
    rows_by_limb: dict[str, list[dict[str, Any]]] = {
        name: [] for names in LIMB_GROUPS.values() for name in names
    }

    for row in profile_data.get("rows", []):
        limb_name = row.get("limb")

        if limb_name in rows_by_limb:
            rows_by_limb[limb_name].append(row)

    measurements = {
        name: _measurement_for_limb(name, rows_by_limb[name])
        for names in LIMB_GROUPS.values()
        for name in names
    }

    comparisons = {
        "upper_arm_midpoint": _bilateral_comparison(
            measurements["right_upper_arm"],
            measurements["left_upper_arm"],
            "midpoint_girth",
        ),
        "forearm_midpoint": _bilateral_comparison(
            measurements["right_forearm"],
            measurements["left_forearm"],
            "midpoint_girth",
        ),
        "calf_maximum": _bilateral_comparison(
            measurements["right_calf"],
            measurements["left_calf"],
            "maximum_observed_girth",
        ),
    }

    return {
        "status": "GEOMETRIC_PROFILES_AVAILABLE_NOT_TAPE_VALIDATED",
        "measurement_method": "MESH_CROSS_SECTION_PROFILE",
        "anatomical_validation": "NOT_TAPE_VALIDATED",
        "measurements": measurements,
        "bilateral_comparisons": comparisons,
    }


def save_measurement_report(
    report: dict[str, Any],
    output_json: str | Path,
    output_csv: str | Path,
) -> None:
    output_json = Path(output_json)
    output_csv = Path(output_csv)

    output_json.parent.mkdir(parents=True, exist_ok=True)

    output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    columns = [
        "limb",
        "measurement",
        "perimeter_cm",
        "fraction",
        "width_cm",
        "depth_cm",
        "area_cm2",
        "status",
        "anatomical_validation",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for limb_name, data in report["measurements"].items():
            for measurement_name in (
                "midpoint_girth",
                "maximum_observed_girth",
            ):
                measurement = data.get(measurement_name)

                if not measurement:
                    continue

                writer.writerow({
                    "limb": limb_name,
                    "measurement": measurement_name,
                    "perimeter_cm": measurement.get("perimeter_cm"),
                    "fraction": measurement.get(
                        "target_fraction",
                        measurement.get("fraction"),
                    ),
                    "width_cm": measurement.get("width_cm"),
                    "depth_cm": measurement.get("depth_cm"),
                    "area_cm2": measurement.get("area_cm2"),
                    "status": measurement.get("status"),
                    "anatomical_validation": data.get(
                        "anatomical_validation"
                    ),
                })

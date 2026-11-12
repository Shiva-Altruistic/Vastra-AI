import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path


def add_prediction(rows, subject_id, name, value, status, method,
                   report_path, generated_at, height_cm,
                   height_verified, height_status, height_source,
                   height_verification_method,
                   height_verification_recorded_at_utc,
                   scale_cm_per_model_unit, extra=None):
    if value is None:
        return

    rows.append({
        "subject_id": subject_id,
        "measurement_type": name,
        "predicted_cm": round(float(value), 4),
        "reference_cm": "",
        "reference_status": "unverified",
        "geometry_status": status,
        "extraction_method": method,
        "height_cm": height_cm,
        "height_verified": height_verified,
        "height_status": height_status,
        "height_source": height_source,
        "height_verification_method": height_verification_method,
        "height_verification_recorded_at_utc": (
            height_verification_recorded_at_utc
        ),
        "scale_cm_per_model_unit": scale_cm_per_model_unit,
        "source_report": str(report_path),
        "generated_at_utc": generated_at,
        "additional_geometry": json.dumps(extra or {}),
    })


def main():
    parser = argparse.ArgumentParser(
        description="Export geometric predictions from a SAM3D report."
    )
    parser.add_argument("--report", required=True)
    parser.add_argument("--subject-id", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    report_path = Path(args.report).resolve()
    output_path = Path(args.output).resolve()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    measurements = report["measurements"]
    calibration = report["calibration"]

    height_cm = calibration.get("known_height_cm")
    height_verified = calibration.get(
        "height_calibration_verified", False
    )
    height_status = calibration.get(
        "height_status",
        "VERIFIED" if height_verified else "UNVERIFIED"
    )
    height_source = calibration.get(
        "height_source",
        "LEGACY_REPORT_UNVERIFIED"
    )
    height_verification_method = calibration.get(
        "height_verification_method"
    )
    height_verification_recorded_at_utc = calibration.get(
        "height_verification_recorded_at_utc"
    )
    scale_cm_per_model_unit = calibration.get(
        "cm_per_model_unit"
    )

    if not isinstance(height_verified, bool):
        raise ValueError("height_calibration_verified must be boolean.")

    expected_status = "VERIFIED" if height_verified else "UNVERIFIED"
    if height_status != expected_status:
        raise ValueError(
            "Inconsistent height provenance: height_status does not "
            "match height_calibration_verified."
        )

    if height_verified and not height_source:
        raise ValueError("Verified height is missing its source.")

    if height_verified and not height_verification_method:
        raise ValueError("Verified height is missing its verification method.")

    measurement_metadata = report.get("measurement_metadata", {})
    for measurement_name, metadata in measurement_metadata.items():
        metadata_verified = metadata.get(
            "height_calibration_verified", False
        )
        if metadata_verified != height_verified:
            raise ValueError(
                "Inconsistent height provenance in measurement metadata: "
                f"{measurement_name}"
            )

    generated_at = report.get(
        "generated_at_utc",
        datetime.now(timezone.utc).isoformat()
    )

    rows = []

    def add(name, value, status, method, extra=None):
        add_prediction(
            rows,
            args.subject_id,
            name,
            value,
            status,
            method,
            report_path,
            generated_at,
            height_cm,
            height_verified,
            height_status,
            height_source,
            height_verification_method,
            height_verification_recorded_at_utc,
            scale_cm_per_model_unit,
            extra,
        )

    # Pelvic and waist-region geometric contours.
    hip = measurements.get("hip_plane", {})
    add(
        "hip_region_perimeter",
        hip.get("perimeter_cm"),
        hip.get("status", "UNKNOWN"),
        "Selected horizontal pelvic mesh contour",
        {
            "width_cm": hip.get("width_cm"),
            "depth_cm": hip.get("depth_cm"),
            "heuristic_score": hip.get("heuristic_score"),
            "heuristic_score_is_accuracy": False,
        },
    )

    waist = measurements.get("waist_region", {})
    add(
        "waist_region_perimeter",
        waist.get("perimeter_cm"),
        waist.get("status", "UNKNOWN"),
        "Minimum-perimeter candidate in scanned torso region",
        {
            "width_cm": waist.get("width_cm"),
            "depth_cm": waist.get("depth_cm"),
            "fraction": waist.get("fraction"),
        },
    )

    # Bilateral upper-thigh contours.
    thigh = measurements.get("upper_thigh", {})
    add(
        "upper_thigh_right",
        thigh.get("positive_x_side_perimeter_cm"),
        thigh.get("status", "UNKNOWN"),
        "Positive-X upper-thigh cross-section",
    )
    add(
        "upper_thigh_left",
        thigh.get("negative_x_side_perimeter_cm"),
        thigh.get("status", "UNKNOWN"),
        "Negative-X upper-thigh cross-section",
    )

    # Limb measurements.
    limb_data = measurements.get(
        "anatomical_limb_measurements", {}
    ).get("measurements", {})

    limb_mappings = [
        ("right_upper_arm", "midpoint_girth",
         "upper_arm_midpoint_right"),
        ("left_upper_arm", "midpoint_girth",
         "upper_arm_midpoint_left"),
        ("right_forearm", "midpoint_girth",
         "forearm_midpoint_right"),
        ("left_forearm", "midpoint_girth",
         "forearm_midpoint_left"),
        ("right_calf", "maximum_observed_girth",
         "calf_maximum_right"),
        ("left_calf", "maximum_observed_girth",
         "calf_maximum_left"),
    ]

    for limb_name, field, export_name in limb_mappings:
        limb = limb_data.get(limb_name, {})
        metric = limb.get(field, {})

        add(
            export_name,
            metric.get("perimeter_cm"),
            metric.get("status", "UNAVAILABLE"),
            f"{limb_name}: {field}",
            {
                "fraction": metric.get("fraction"),
                "scope": metric.get("scope"),
                "width_cm": metric.get("width_cm"),
                "depth_cm": metric.get("depth_cm"),
                "valid_sections": limb.get("valid_sections"),
                "sampled_sections": limb.get("sampled_sections"),
            },
        )

    if not rows:
        raise RuntimeError("No usable predictions found in report.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 60)
    print("GEOMETRIC PREDICTION EXPORT")
    print("=" * 60)
    print("Subject:", args.subject_id)
    print("Predictions exported:", len(rows))
    print("Height:", height_cm, "cm")
    print("Height verified:", height_verified)
    print("Height status:", height_status)
    print("Height source:", height_source)
    print("Height verification method:", height_verification_method)
    print("Scale:", scale_cm_per_model_unit, "cm/unit")
    print("Output:", output_path)

    for row in rows:
        print(
            f"{row['measurement_type']:<30} "
            f"{row['predicted_cm']:>9.2f} cm"
        )

    print("=" * 60)


if __name__ == "__main__":
    main()

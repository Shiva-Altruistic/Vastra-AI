import argparse
import csv
import math
import statistics
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "validation" / "physical_measurement_collection_stage16.csv"
OUTPUT = ROOT / "validation" / "measurement_quality_report_stage16.csv"

READINGS = ["repeat_1_cm", "repeat_2_cm", "repeat_3_cm"]

OUTPUT_FIELDS = [
    "subject_id",
    "measurement_type",
    "predicted_cm",
    "repeat_1_cm",
    "repeat_2_cm",
    "repeat_3_cm",
    "median_reference_cm",
    "minimum_reading_cm",
    "maximum_reading_cm",
    "reading_range_cm",
    "standard_deviation_cm",
    "coefficient_of_variation_percent",
    "max_allowed_range_cm",
    "max_allowed_cv_percent",
    "height_cm",
    "height_verified",
    "height_status",
    "height_source",
    "height_verification_method",
    "height_verification_recorded_at_utc",
    "scale_cm_per_model_unit",
    "prediction_source_report",
    "prediction_generated_at_utc",
    "measurement_location_notes",
    "measurement_session",
    "measurement_datetime",
    "same_body_state_confirmed",
    "protocol_id",
    "protocol_status",
    "quality_status",
    "quality_flags",
    "review_status",
]


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"No CSV header found: {path}")
        return reader.fieldnames, list(reader)


def positive_number(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} is missing or not numeric")

    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be positive and finite")

    return number


def metadata_issues(row):
    issues = []

    try:
        positive_number(row.get("height_cm"), "height_cm")
    except ValueError:
        issues.append("HEIGHT_INVALID")

    if row.get("height_verified", "").strip().lower() != "true":
        issues.append("HEIGHT_NOT_VERIFIED")

    if row.get("height_status", "").strip() != "VERIFIED":
        issues.append("HEIGHT_STATUS_NOT_VERIFIED")

    if not row.get("height_source", "").strip():
        issues.append("HEIGHT_SOURCE_MISSING")

    if not row.get("height_verification_method", "").strip():
        issues.append("HEIGHT_VERIFICATION_METHOD_MISSING")

    if not row.get("height_verification_recorded_at_utc", "").strip():
        issues.append("HEIGHT_VERIFICATION_TIMESTAMP_MISSING")

    try:
        positive_number(
            row.get("scale_cm_per_model_unit"),
            "scale_cm_per_model_unit",
        )
    except ValueError:
        issues.append("SCALE_INVALID")

    if not row.get("prediction_source_report", "").strip():
        issues.append("PREDICTION_SOURCE_MISSING")

    if not row.get("prediction_generated_at_utc", "").strip():
        issues.append("PREDICTION_TIMESTAMP_MISSING")

    if row.get("protocol_status", "").strip() != "PROVISIONAL":
        issues.append("PROTOCOL_NOT_PROVISIONAL")

    if not row.get("protocol_id", "").strip():
        issues.append("PROTOCOL_ID_MISSING")

    if not row.get("measurement_location_notes", "").strip():
        issues.append("LOCATION_NOT_DOCUMENTED")

    if not row.get("measurement_session", "").strip():
        issues.append("SESSION_ID_MISSING")

    if not row.get("measurement_datetime", "").strip():
        issues.append("MEASUREMENT_DATETIME_MISSING")

    if row.get("same_body_state_confirmed", "").strip().lower() != "true":
        issues.append("SAME_BODY_STATE_NOT_CONFIRMED")

    if row.get("measurement_type", "").startswith("forearm_"):
        if "wrist" not in row.get("measurement_location_notes", "").lower():
            issues.append("WRIST_PROXY_CORRESPONDENCE_NOT_DOCUMENTED")

    return issues


def atomic_write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temp_path.replace(path)


def main():
    parser = argparse.ArgumentParser(
        description="Audit repeat physical measurement consistency."
    )
    parser.add_argument("--max-range-cm", type=float, default=1.0)
    parser.add_argument("--max-cv-percent", type=float, default=1.0)
    args = parser.parse_args()

    if (
        not math.isfinite(args.max_range_cm)
        or not math.isfinite(args.max_cv_percent)
        or args.max_range_cm <= 0
        or args.max_cv_percent <= 0
    ):
        raise SystemExit("Thresholds must be positive and finite.")

    if not INPUT.exists():
        raise SystemExit(f"Collection file not found: {INPUT}")

    headers, rows = read_rows(INPUT)

    required = set(OUTPUT_FIELDS) - {
        "median_reference_cm",
        "minimum_reading_cm",
        "maximum_reading_cm",
        "reading_range_cm",
        "standard_deviation_cm",
        "coefficient_of_variation_percent",
        "max_allowed_range_cm",
        "max_allowed_cv_percent",
        "quality_status",
        "quality_flags",
        "review_status",
    }
    missing = required - set(headers)

    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    seen = set()
    results = []

    for row in rows:
        subject = row.get("subject_id", "").strip()
        measurement = row.get("measurement_type", "").strip()

        if not subject or not measurement:
            raise SystemExit("Blank subject_id or measurement_type")

        key = (subject, measurement)
        if key in seen:
            raise SystemExit(f"Duplicate record: {key}")
        seen.add(key)

        result = {
            field: row.get(field, "")
            for field in OUTPUT_FIELDS
        }

        result.update({
            "median_reference_cm": "",
            "minimum_reading_cm": "",
            "maximum_reading_cm": "",
            "reading_range_cm": "",
            "standard_deviation_cm": "",
            "coefficient_of_variation_percent": "",
            "max_allowed_range_cm": f"{args.max_range_cm:.3f}",
            "max_allowed_cv_percent": f"{args.max_cv_percent:.3f}",
            "quality_status": "INCOMPLETE_READINGS",
            "quality_flags": "",
            "review_status": "NOT_READY",
        })

        try:
            readings = [
                positive_number(row.get(field), field)
                for field in READINGS
            ]
        except ValueError as exc:
            result["quality_flags"] = str(exc)
            results.append(result)
            continue

        median = statistics.median(readings)
        minimum = min(readings)
        maximum = max(readings)
        reading_range = maximum - minimum
        std_dev = statistics.stdev(readings)
        cv = (std_dev / median) * 100.0

        result.update({
            "median_reference_cm": f"{median:.3f}",
            "minimum_reading_cm": f"{minimum:.3f}",
            "maximum_reading_cm": f"{maximum:.3f}",
            "reading_range_cm": f"{reading_range:.3f}",
            "standard_deviation_cm": f"{std_dev:.3f}",
            "coefficient_of_variation_percent": f"{cv:.3f}",
        })

        flags = []

        if reading_range > args.max_range_cm:
            flags.append("READING_RANGE_EXCEEDED")

        if cv > args.max_cv_percent:
            flags.append("CV_THRESHOLD_EXCEEDED")

        if flags:
            result["quality_status"] = "REMEASUREMENT_REQUIRED"
            result["quality_flags"] = ";".join(flags)
            result["review_status"] = "NOT_READY"
            results.append(result)
            continue

        result["quality_status"] = "REPEAT_CONSISTENCY_PASSED"

        issues = metadata_issues(row)

        if issues:
            result["quality_flags"] = ";".join(issues)
            result["review_status"] = "METADATA_PENDING"
        else:
            result["quality_flags"] = "NONE"
            result["review_status"] = "READY_FOR_MANUAL_REVIEW"

        results.append(result)

    atomic_write(OUTPUT, OUTPUT_FIELDS, results)

    counts = {}
    for row in results:
        status = row["quality_status"]
        counts[status] = counts.get(status, 0) + 1

    print("=" * 65)
    print("STAGE 16C - MEASUREMENT REPEATABILITY AUDIT")
    print("=" * 65)
    print("Records:", len(results))
    print("Maximum range:", args.max_range_cm, "cm")
    print("Maximum CV:", args.max_cv_percent, "%")
    print("Output:", OUTPUT)

    for status, count in sorted(counts.items()):
        print(f"{status:<32}{count}")

    print("\nRepeatability is not measurement accuracy.")
    print("No validation references were modified or verified.")
    print("REPEATABILITY REPORT GENERATION: PASSED")


if __name__ == "__main__":
    main()

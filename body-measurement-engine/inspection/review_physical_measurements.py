import csv
import math
import statistics
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "validation" / "physical_measurement_collection_stage16.csv"
OUTPUT = ROOT / "validation" / "physical_measurement_review_stage16.csv"

READINGS = ["repeat_1_cm", "repeat_2_cm", "repeat_3_cm"]

OUTPUT_FIELDS = [
    "subject_id",
    "measurement_type",
    "predicted_cm",
    "median_reference_cm",
    "repeat_1_cm",
    "repeat_2_cm",
    "repeat_3_cm",
    "reading_range_cm",
    "height_cm",
    "height_verified",
    "height_status",
    "height_source",
    "scale_cm_per_model_unit",
    "prediction_source_report",
    "prediction_generated_at_utc",
    "protocol_id",
    "protocol_status",
    "measurement_location_notes",
    "measurement_session",
    "measurement_datetime",
    "same_body_state_confirmed",
    "pose",
    "clothing",
    "image_view",
    "reconstruction_notes",
    "collector_notes",
    "review_status",
    "review_notes",
]


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header")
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

    for field in ("pose", "clothing", "image_view"):
        if not row.get(field, "").strip():
            issues.append(f"{field.upper()}_MISSING")

    if row.get("measurement_type", "").startswith("forearm_"):
        notes = row.get("measurement_location_notes", "").lower()
        if "wrist" not in notes:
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
    if not INPUT.exists():
        raise SystemExit(f"Collection sheet not found: {INPUT}")

    headers, rows = read_rows(INPUT)

    required = set(OUTPUT_FIELDS) - {
        "median_reference_cm",
        "reading_range_cm",
        "review_status",
        "review_notes",
    }
    missing = required - set(headers)

    if missing:
        raise SystemExit(f"Missing input columns: {sorted(missing)}")

    if not rows:
        raise SystemExit("Collection sheet contains no records")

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

        output = {
            field: row.get(field, "")
            for field in OUTPUT_FIELDS
        }
        output["median_reference_cm"] = ""
        output["reading_range_cm"] = ""
        output["review_status"] = ""
        output["review_notes"] = ""

        try:
            readings = [
                positive_number(row.get(field), field)
                for field in READINGS
            ]
        except ValueError as exc:
            output["review_status"] = "INCOMPLETE_READINGS"
            output["review_notes"] = str(exc)
            results.append(output)
            continue

        median = statistics.median(readings)
        reading_range = max(readings) - min(readings)

        output["median_reference_cm"] = f"{median:.3f}"
        output["reading_range_cm"] = f"{reading_range:.3f}"

        issues = metadata_issues(row)

        if issues:
            output["review_status"] = "METADATA_PENDING"
            output["review_notes"] = ";".join(issues)
        else:
            output["review_status"] = "READY_FOR_MANUAL_REVIEW"
            output["review_notes"] = (
                "Three readings and required metadata present. "
                "Human protocol and anatomical correspondence review required."
            )

        results.append(output)

    atomic_write(OUTPUT, OUTPUT_FIELDS, results)

    counts = {}
    for row in results:
        status = row["review_status"]
        counts[status] = counts.get(status, 0) + 1

    print("=" * 65)
    print("STAGE 16C - PHYSICAL MEASUREMENT REVIEW")
    print("=" * 65)
    print("Input records:", len(rows))
    print("Unique subject/measurement pairs:", len(seen))
    print("Output:", OUTPUT)

    for status, count in sorted(counts.items()):
        print(f"{status:<32}{count}")

    print("\nNo validation references were modified or verified.")
    print("REVIEW GENERATION: PASSED")


if __name__ == "__main__":
    main()

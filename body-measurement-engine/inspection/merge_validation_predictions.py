import argparse
import csv
import math
import os
import tempfile
from pathlib import Path


PROVENANCE_FIELDS = {
    "height_cm",
    "height_verified",
    "height_status",
    "height_source",
    "height_verification_method",
    "height_verification_recorded_at_utc",
    "scale_cm_per_model_unit",
}

PROTECTED_REFERENCE_FIELDS = {
    "reference_cm",
    "reference_status",
    "measurement_protocol",
    "image_view",
    "pose",
    "clothing",
    "reconstruction_notes",
}

VALID_REFERENCE_STATUSES = {"", "unverified", "verified"}


def read_csv(path):
    with Path(path).open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def validate_prediction(row, row_number):
    missing = PROVENANCE_FIELDS - set(row)
    if missing:
        raise ValueError(
            f"Prediction row {row_number} missing provenance fields: "
            f"{sorted(missing)}"
        )

    verified_raw = row["height_verified"].strip().lower()
    if verified_raw not in {"true", "false"}:
        raise ValueError(
            f"Prediction row {row_number}: invalid height_verified value"
        )

    verified = verified_raw == "true"
    status = row["height_status"].strip().upper()
    source = row["height_source"].strip()
    method = row["height_verification_method"].strip()
    recorded_at = row["height_verification_recorded_at_utc"].strip()

    expected_status = "VERIFIED" if verified else "UNVERIFIED"
    if status != expected_status:
        raise ValueError(
            f"Prediction row {row_number}: height status {status!r} "
            f"does not match height_verified={verified}"
        )

    if not source:
        raise ValueError(
            f"Prediction row {row_number}: missing height source"
        )

    if verified and not (method and recorded_at):
        raise ValueError(
            f"Prediction row {row_number}: verified height requires "
            "verification method and timestamp"
        )

    try:
        height = float(row["height_cm"])
        scale = float(row["scale_cm_per_model_unit"])
    except (TypeError, ValueError):
        raise ValueError(
            f"Prediction row {row_number}: invalid height or scale"
        )

    if not math.isfinite(height) or height <= 0:
        raise ValueError(
            f"Prediction row {row_number}: height must be positive and finite"
        )

    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"Prediction row {row_number}: scale must be positive and finite"
        )

    try:
        predicted = float(row["predicted_cm"])
    except (TypeError, ValueError):
        raise ValueError(
            f"Prediction row {row_number}: invalid predicted_cm"
        )

    if not math.isfinite(predicted) or predicted <= 0:
        raise ValueError(
            f"Prediction row {row_number}: prediction must be positive and finite"
        )


def atomic_write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temp_path = Path(f.name)
            writer = csv.DictWriter(
                f, fieldnames=fields, extrasaction="raise"
            )
            writer.writeheader()
            writer.writerows(rows)

        os.replace(temp_path, path)

    except Exception:
        if temp_path and temp_path.exists():
            temp_path.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Merge geometric predictions while preserving references."
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--validation", required=True)
    args = parser.parse_args()

    predictions, prediction_fields = read_csv(args.predictions)
    existing, validation_fields = read_csv(args.validation)

    required_identity = {"subject_id", "measurement_type"}
    if not required_identity.issubset(prediction_fields):
        raise ValueError("Prediction CSV is missing identity columns")

    if not required_identity.issubset(validation_fields):
        raise ValueError("Validation CSV is missing identity columns")

    fields = list(dict.fromkeys(
        validation_fields + prediction_fields
    ))

    records = {}

    for row_number, row in enumerate(existing, start=2):
        key = (
            row.get("subject_id", "").strip(),
            row.get("measurement_type", "").strip(),
        )

        if not all(key):
            raise ValueError(
                f"Invalid existing validation key at row {row_number}: {key}"
            )

        if key in records:
            raise ValueError(
                f"Duplicate existing validation record: {key}"
            )

        reference_status = row.get("reference_status", "").strip().lower()
        if reference_status not in VALID_REFERENCE_STATUSES:
            raise ValueError(
                f"Invalid reference_status for {key}: {reference_status}"
            )

        records[key] = row

    seen_predictions = set()

    for row_number, prediction in enumerate(predictions, start=2):
        key = (
            prediction.get("subject_id", "").strip(),
            prediction.get("measurement_type", "").strip(),
        )

        if not all(key):
            raise ValueError(
                f"Invalid prediction key at row {row_number}: {key}"
            )

        if key in seen_predictions:
            raise ValueError(
                f"Duplicate prediction key: {key}"
            )
        seen_predictions.add(key)

        validate_prediction(prediction, row_number)

    added = 0
    updated = 0

    for prediction in predictions:
        key = (
            prediction["subject_id"].strip(),
            prediction["measurement_type"].strip(),
        )

        if key not in records:
            row = {field: "" for field in fields}
            row.update(prediction)
            row["reference_status"] = "unverified"
            records[key] = row
            added += 1
            continue

        row = records[key]

        # Update prediction fields, but never overwrite physical references.
        for field, value in prediction.items():
            if field not in PROTECTED_REFERENCE_FIELDS:
                row[field] = value

        if not row.get("reference_status"):
            row["reference_status"] = "unverified"

        updated += 1

    output_rows = list(records.values())

    # Preserve the existing validation file if validation or writing fails.
    atomic_write_csv(args.validation, fields, output_rows)

    print("Validation dataset merge complete")
    print("Predictions added:", added)
    print("Existing records updated:", updated)
    print("Total records:", len(records))
    print("Prediction provenance validation: PASSED")
    print("Reference protection: ENABLED")
    print("Atomic CSV replacement: ENABLED")
    print("Output:", args.validation)


if __name__ == "__main__":
    main()

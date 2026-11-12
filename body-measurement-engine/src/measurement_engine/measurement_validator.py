import csv
import math
from collections import defaultdict
from pathlib import Path


REQUIRED_FIELDS = {
    "subject_id",
    "measurement_type",
    "predicted_cm",
    "reference_cm",
    "reference_status",
}


def _positive_number(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} must be numeric: {value!r}")

    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be finite and positive.")

    return number


def evaluate_measurement(predicted_cm, reference_cm):
    predicted = _positive_number(predicted_cm, "predicted_cm")
    reference = _positive_number(reference_cm, "reference_cm")

    error = predicted - reference

    return {
        "predicted_cm": predicted,
        "reference_cm": reference,
        "signed_error_cm": error,
        "absolute_error_cm": abs(error),
        "absolute_percentage_error": abs(error) / reference * 100,
        "squared_error_cm2": error ** 2,
    }


def _summarize(records):
    results = [
        evaluate_measurement(row["predicted_cm"], row["reference_cm"])
        for row in records
    ]

    errors = [r["signed_error_cm"] for r in results]
    absolute_errors = [abs(e) for e in errors]
    percentage_errors = [
        r["absolute_percentage_error"] for r in results
    ]

    count = len(results)

    return {
        "sample_count": count,
        "mae_cm": sum(absolute_errors) / count,
        "bias_cm": sum(errors) / count,
        "rmse_cm": math.sqrt(
            sum(e ** 2 for e in errors) / count
        ),
        "mape_percent": sum(percentage_errors) / count,
        "maximum_absolute_error_cm": max(absolute_errors),
        "individual_results": results,
    }


def evaluate_dataset(records):
    """
    Evaluate explicitly supplied reference records.

    The caller is responsible for ensuring these references are verified.
    """
    if not records:
        raise ValueError("At least one validation record is required.")

    return _summarize(records)


def evaluate_validation_csv(csv_path):
    """
    Evaluate only rows explicitly marked reference_status=verified.

    Unverified and blank reference rows are excluded.
    Results are grouped by measurement_type.
    """
    csv_path = Path(csv_path)

    with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f"Validation CSV missing columns: {sorted(missing)}"
            )

        rows = list(reader)

    grouped = defaultdict(list)
    excluded = []

    for line_number, row in enumerate(rows, start=2):
        status = (row.get("reference_status") or "").strip().lower()

        if status != "verified":
            excluded.append({
                "line": line_number,
                "subject_id": row.get("subject_id", ""),
                "measurement_type": row.get("measurement_type", ""),
                "reason": "Reference is not explicitly verified",
            })
            continue

        measurement_type = (
            row.get("measurement_type") or ""
        ).strip()

        subject_id = (row.get("subject_id") or "").strip()

        if not measurement_type or not subject_id:
            raise ValueError(
                f"Line {line_number}: subject_id and measurement_type "
                "are required."
            )

        grouped[measurement_type].append({
            "predicted_cm": row["predicted_cm"],
            "reference_cm": row["reference_cm"],
        })

    if not grouped:
        return {
            "status": "NO_VERIFIED_REFERENCE_DATA",
            "verified_sample_count": 0,
            "excluded_row_count": len(excluded),
            "excluded_rows": excluded,
            "by_measurement_type": {},
        }

    results = {
        measurement_type: _summarize(records)
        for measurement_type, records in sorted(grouped.items())
    }

    total = sum(
        result["sample_count"] for result in results.values()
    )

    return {
        "status": "EVALUATED",
        "verified_sample_count": total,
        "excluded_row_count": len(excluded),
        "excluded_rows": excluded,
        "by_measurement_type": results,
    }

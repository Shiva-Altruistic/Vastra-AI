import argparse
import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS = ROOT / "outputs" / "geometric_predictions.csv"
PROTOCOLS = ROOT / "validation" / "measurement_protocols.csv"

DEFAULT_OUTPUT = (
    ROOT / "validation"
    / "physical_measurement_collection_stage16.csv"
)

FIELDS = [
    "subject_id",
    "measurement_type",
    "predicted_cm",
    "prediction_source_report",
    "prediction_generated_at_utc",
    "height_cm",
    "height_verified",
    "height_status",
    "height_source",
    "height_verification_method",
    "height_verification_recorded_at_utc",
    "scale_cm_per_model_unit",
    "repeat_1_cm",
    "repeat_2_cm",
    "repeat_3_cm",
    "median_reference_cm",
    "protocol_id",
    "protocol_status",
    "measurement_protocol",
    "measurement_location_notes",
    "measurement_session",
    "measurement_datetime",
    "same_body_state_confirmed",
    "pose",
    "clothing",
    "image_view",
    "reconstruction_notes",
    "collector_notes",
    "collection_status",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)

        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")

        return reader.fieldnames, list(reader)


def positive_number(value, field):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field} is missing or not numeric")

    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be positive and finite")

    return number


def validate_prediction(row):
    subject = row.get("subject_id", "").strip()
    measurement = row.get("measurement_type", "").strip()

    if not subject or not measurement:
        raise ValueError("Blank subject_id or measurement_type")

    positive_number(row.get("predicted_cm"), "predicted_cm")
    positive_number(row.get("height_cm"), "height_cm")
    positive_number(
        row.get("scale_cm_per_model_unit"),
        "scale_cm_per_model_unit",
    )

    verified_text = row.get("height_verified", "").strip().lower()

    if verified_text not in {"true", "false"}:
        raise ValueError("height_verified must be true or false")

    verified = verified_text == "true"

    expected_status = "VERIFIED" if verified else "UNVERIFIED"

    if row.get("height_status", "").strip() != expected_status:
        raise ValueError("Height status conflicts with height_verified")

    if not row.get("height_source", "").strip():
        raise ValueError("Prediction is missing height_source")

    if verified:
        if not row.get("height_verification_method", "").strip():
            raise ValueError("Verified height is missing verification method")

        if not row.get("height_verification_recorded_at_utc", "").strip():
            raise ValueError("Verified height is missing verification timestamp")

    if not row.get("source_report", "").strip():
        raise ValueError("Prediction is missing source_report")

    if not row.get("generated_at_utc", "").strip():
        raise ValueError("Prediction is missing generated_at_utc")


def main():
    parser = argparse.ArgumentParser(
        description="Generate a provenance-preserving physical collection sheet."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="New output CSV path. Existing files are never overwritten.",
    )
    args = parser.parse_args()

    output = args.output.expanduser().resolve()

    if output.exists():
        raise SystemExit(
            f"Refusing to overwrite existing collection:\n{output}"
        )

    if not PREDICTIONS.exists():
        raise SystemExit(f"Predictions not found: {PREDICTIONS}")

    if not PROTOCOLS.exists():
        raise SystemExit(f"Protocol registry not found: {PROTOCOLS}")

    prediction_headers, predictions = read_csv(PREDICTIONS)
    _, protocols = read_csv(PROTOCOLS)

    required_prediction_fields = {
        "subject_id",
        "measurement_type",
        "predicted_cm",
        "height_cm",
        "height_verified",
        "height_status",
        "height_source",
        "height_verification_method",
        "height_verification_recorded_at_utc",
        "scale_cm_per_model_unit",
        "source_report",
        "generated_at_utc",
    }

    missing = required_prediction_fields - set(prediction_headers)

    if missing:
        raise SystemExit(
            f"Prediction CSV missing provenance fields: {sorted(missing)}"
        )

    protocol_map = {}

    for protocol in protocols:
        measurement = protocol["measurement_type"]

        if measurement in protocol_map:
            raise SystemExit(
                f"Duplicate protocol definition: {measurement}"
            )

        protocol_map[measurement] = protocol

    selected = []
    seen = set()

    for prediction in predictions:
        measurement = prediction["measurement_type"].strip()
        protocol = protocol_map.get(measurement)

        if protocol is None:
            continue

        if protocol["comparability_status"] != "PROVISIONAL":
            continue

        validate_prediction(prediction)

        key = (
            prediction["subject_id"].strip(),
            measurement,
        )

        if key in seen:
            raise SystemExit(f"Duplicate prediction record: {key}")

        seen.add(key)

        selected.append({
            "subject_id": key[0],
            "measurement_type": measurement,
            "predicted_cm": prediction["predicted_cm"],
            "prediction_source_report": prediction["source_report"],
            "prediction_generated_at_utc": prediction["generated_at_utc"],
            "height_cm": prediction["height_cm"],
            "height_verified": prediction["height_verified"].lower(),
            "height_status": prediction["height_status"],
            "height_source": prediction["height_source"],
            "height_verification_method": (
                prediction["height_verification_method"]
            ),
            "height_verification_recorded_at_utc": (
                prediction["height_verification_recorded_at_utc"]
            ),
            "scale_cm_per_model_unit": (
                prediction["scale_cm_per_model_unit"]
            ),
            "repeat_1_cm": "",
            "repeat_2_cm": "",
            "repeat_3_cm": "",
            "median_reference_cm": "",
            "protocol_id": protocol["protocol_id"],
            "protocol_status": protocol["comparability_status"],
            "measurement_protocol": protocol["physical_reference_protocol"],
            "measurement_location_notes": "",
            "measurement_session": "",
            "measurement_datetime": "",
            "same_body_state_confirmed": "",
            "pose": "standing_relaxed",
            "clothing": "fitted_clothing",
            "image_view": "front",
            "reconstruction_notes": "",
            "collector_notes": "",
            "collection_status": "PENDING",
        })

    if not selected:
        raise SystemExit("No provisional predictions found.")

    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)

    print("=" * 65)
    print("STAGE 16B - PHYSICAL COLLECTION SHEET")
    print("=" * 65)
    print("Records:", len(selected))
    print("Unique subjects:", len({r["subject_id"] for r in selected}))
    print("Height statuses:", sorted({
        r["height_status"] for r in selected
    }))
    print("Provenance fields: PRESERVED")
    print("Overwrite protection: ENABLED")
    print("Output:", output)
    print("\nMEASUREMENTS")

    for row in selected:
        print(
            f"{row['measurement_type']:<30}"
            f"{float(row['predicted_cm']):>8.2f} cm"
            f" | Height: {row['height_status']}"
        )

    print("\nSTAGE 16B COLLECTION GENERATION: PASSED")


if __name__ == "__main__":
    main()

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = {
    "predictions": ROOT / "outputs" / "geometric_predictions.csv",
    "collection": ROOT / "validation" / "physical_measurement_collection.csv",
    "validation": ROOT / "validation" / "measurement_validation.csv",
    "protocols": ROOT / "validation" / "measurement_protocols.csv",
}

OUTPUT = ROOT / "validation" / "height_calibration_audit.csv"

def load(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        return reader.fieldnames, list(reader)

def positive_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number > 0 else None
    except (TypeError, ValueError):
        return None

def is_true(value):
    return str(value).strip().lower() == "true"

def main():
    data = {}
    for name, path in FILES.items():
        headers, rows = load(path)
        data[name] = (headers, rows)

    checks = []

    def add(name, passed, details):
        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        })

    prediction_headers, predictions = data["predictions"]
    collection_headers, collection = data["collection"]
    validation_headers, validation = data["validation"]

    required_prediction = {
        "subject_id", "measurement_type", "predicted_cm",
        "height_cm", "height_verified",
    }
    required_collection = {
        "subject_id", "measurement_type", "height_cm",
        "height_verified",
    }
    required_validation = {
        "subject_id", "measurement_type", "reference_cm",
        "reference_status",
    }

    add(
        "Prediction schema",
        required_prediction.issubset(prediction_headers),
        f"Missing fields: {sorted(required_prediction - set(prediction_headers))}",
    )
    add(
        "Collection schema",
        required_collection.issubset(collection_headers),
        f"Missing fields: {sorted(required_collection - set(collection_headers))}",
    )
    add(
        "Validation schema",
        required_validation.issubset(validation_headers),
        f"Missing fields: {sorted(required_validation - set(validation_headers))}",
    )

    if not all([
        required_prediction.issubset(prediction_headers),
        required_collection.issubset(collection_headers),
        required_validation.issubset(validation_headers),
    ]):
        raise SystemExit("HEIGHT CALIBRATION AUDIT: FAILED — schema incomplete")

    prediction_keys = set()
    collection_keys = set()
    validation_keys = set()

    prediction_heights = defaultdict(set)
    collection_heights = defaultdict(set)

    prediction_verified = []
    verified_reference_without_height = []
    duplicate_keys = []

    for row in predictions:
        key = (row["subject_id"].strip(), row["measurement_type"].strip())
        if key in prediction_keys:
            duplicate_keys.append(("prediction", key))
        prediction_keys.add(key)

        height = positive_number(row["height_cm"])
        if height is not None:
            prediction_heights[key[0]].add(height)

        if is_true(row["height_verified"]):
            prediction_verified.append(key)

    for row in collection:
        key = (row["subject_id"].strip(), row["measurement_type"].strip())
        if key in collection_keys:
            duplicate_keys.append(("collection", key))
        collection_keys.add(key)

        height = positive_number(row["height_cm"])
        if height is not None:
            collection_heights[key[0]].add(height)

    for row in validation:
        key = (row["subject_id"].strip(), row["measurement_type"].strip())
        if key in validation_keys:
            duplicate_keys.append(("validation", key))
        validation_keys.add(key)

        if row["reference_status"].strip().lower() == "verified":
            if positive_number(row["reference_cm"]) is None:
                verified_reference_without_height.append(key)

    add(
        "Unique subject/measurement keys",
        not duplicate_keys,
        f"Duplicate keys: {duplicate_keys}",
    )

    inconsistent_prediction_heights = {
        subject: sorted(values)
        for subject, values in prediction_heights.items()
        if len(values) > 1
    }
    inconsistent_collection_heights = {
        subject: sorted(values)
        for subject, values in collection_heights.items()
        if len(values) > 1
    }

    add(
        "Prediction height consistency",
        not inconsistent_prediction_heights,
        f"Inconsistent subjects: {inconsistent_prediction_heights}",
    )
    add(
        "Collection height consistency",
        not inconsistent_collection_heights,
        f"Inconsistent subjects: {inconsistent_collection_heights}",
    )

    add(
        "Prediction verification metadata",
        not prediction_verified,
        f"Predictions marked height_verified=true: {prediction_verified}",
    )

    add(
        "Verified reference integrity",
        not verified_reference_without_height,
        f"Verified records with missing/nonpositive reference: "
        f"{verified_reference_without_height}",
    )

    protocol_rows = load(FILES["protocols"])[1]
    protocol_status = {
        row["measurement_type"].strip(): row["comparability_status"].strip()
        for row in protocol_rows
    }

    unmapped_predictions = sorted(
        key for key in prediction_keys
        if key[1] not in protocol_status
    )

    eligible_prediction_keys = {
        key for key in prediction_keys
        if protocol_status.get(key[1]) == "PROVISIONAL"
    }

    collection_without_prediction = sorted(collection_keys - prediction_keys)
    collection_not_eligible = sorted(collection_keys - eligible_prediction_keys)
    eligible_without_collection = sorted(eligible_prediction_keys - collection_keys)

    alignment_passed = (
        not collection_without_prediction
        and not collection_not_eligible
        and not eligible_without_collection
        and not unmapped_predictions
    )

    add(
        "Prediction/collection key alignment",
        alignment_passed,
        f"Eligible predictions={len(eligible_prediction_keys)}; "
        f"collection records={len(collection_keys)}; "
        f"eligible predictions without collection={eligible_without_collection}; "
        f"collection without prediction={collection_without_prediction}; "
        f"collection not eligible={collection_not_eligible}; "
        f"unmapped predictions={unmapped_predictions}",
    )

    results = []
    for subject in sorted(set(prediction_heights) | set(collection_heights)):
        p_values = prediction_heights.get(subject, set())
        c_values = collection_heights.get(subject, set())

        p_height = next(iter(p_values)) if len(p_values) == 1 else None
        c_height = next(iter(c_values)) if len(c_values) == 1 else None

        results.append({
            "subject_id": subject,
            "prediction_height_cm": p_height if p_height is not None else "",
            "prediction_height_verified": any(
                is_true(r["height_verified"])
                for r in predictions if r["subject_id"].strip() == subject
            ),
            "collection_height_cm": c_height if c_height is not None else "",
            "collection_height_verified": any(
                is_true(r["height_verified"])
                for r in collection if r["subject_id"].strip() == subject
            ),
            "height_match": (
                "MATCH" if p_height is not None and c_height is not None
                and math.isclose(p_height, c_height, abs_tol=0.01)
                else "NOT_ESTABLISHED"
            ),
        })

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "subject_id",
            "prediction_height_cm",
            "prediction_height_verified",
            "collection_height_cm",
            "collection_height_verified",
            "height_match",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("HEIGHT CALIBRATION INTEGRITY AUDIT")
    print("=" * 65)
    print("Prediction records:", len(predictions))
    print("Physical collection records:", len(collection))
    print("Validation records:", len(validation))
    print("Subjects inspected:", len(results))

    for result in results:
        print(
            f"{result['subject_id']}: "
            f"prediction={result['prediction_height_cm']} cm "
            f"(verified={result['prediction_height_verified']}), "
            f"collection={result['collection_height_cm']} cm "
            f"(verified={result['collection_height_verified']}), "
            f"match={result['height_match']}"
        )

    print("\nAUDIT CHECKS")
    for check in checks:
        print(f"{check['status']:<6} {check['check']}")
        if check["status"] == "FAIL":
            print("       ", check["details"])

    failed = sum(c["status"] == "FAIL" for c in checks)
    print("\nChecks passed:", len(checks) - failed)
    print("Checks failed:", failed)
    print("Output:", OUTPUT.relative_to(ROOT))

    if failed:
        raise SystemExit("HEIGHT CALIBRATION AUDIT: FAILED")

    print("\nHEIGHT CALIBRATION INTEGRITY AUDIT: PASSED")
    print("This audit checks metadata integrity, not physical height accuracy.")
    print("Accuracy evaluation remains blocked until height is independently verified.")

if __name__ == "__main__":
    main()

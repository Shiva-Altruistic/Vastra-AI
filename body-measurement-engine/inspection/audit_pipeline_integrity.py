import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPORT = ROOT / "outputs/stage14a_unverified_test/body_measurement_report.json"
PREDICTIONS = ROOT / "outputs/stage14a_unverified_test/geometric_predictions.csv"
VALIDATION = ROOT / "validation/measurement_validation.csv"
PROTOCOLS = ROOT / "validation/measurement_protocols.csv"
COLLECTION = ROOT / "validation/physical_measurement_collection.csv"
REVIEW = ROOT / "validation/physical_measurement_review.csv"
QUALITY = ROOT / "validation/measurement_quality_report.csv"

def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader)

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("[PASS]", message)

print("=" * 65)
print("STAGE 15A - END-TO-END PIPELINE INTEGRITY AUDIT")
print("=" * 65)

report = json.loads(REPORT.read_text(encoding="utf-8"))

predictions = read_csv(PREDICTIONS)
validation = read_csv(VALIDATION)
protocols = read_csv(PROTOCOLS)
collection = read_csv(COLLECTION)
review = read_csv(REVIEW)
quality = read_csv(QUALITY)

# Report provenance
calibration = report["calibration"]
check(calibration["height_calibration_verified"] is False,
      "Report height calibration remains unverified")
check(calibration["height_status"] == "UNVERIFIED",
      "Report status is UNVERIFIED")

# Prediction provenance
check(len(predictions) == 10, "Exactly 10 geometric predictions exported")
check(all(r["height_verified"] == "False" for r in predictions),
      "All predictions retain unverified height status")
check(all(r["height_status"] == "UNVERIFIED" for r in predictions),
      "All prediction status fields agree")
check(all(r["height_source"] == "CLI_ARGUMENT_UNVERIFIED" for r in predictions),
      "Prediction height source is preserved")

# Protocol coverage
protocol_map = {r["measurement_type"]: r for r in protocols}
check(len(protocol_map) == len(protocols),
      "Protocol registry has unique measurement types")

for row in predictions:
    measurement_type = row["measurement_type"]
    check(measurement_type in protocol_map,
          f"Protocol exists for {measurement_type}")

# Validation references
check(len(validation) == 16, "Validation dataset contains 16 records")
check(
    all(r.get("reference_status", "").lower() != "verified"
        for r in validation),
    "No unverified physical reference has been promoted to verified"
)

# Physical collection
check(len(collection) == 8, "Physical collection contains 8 provisional measurements")
check(len(review) == 8, "Physical review contains 8 records")
check(len(quality) == 8, "Measurement quality report contains 8 records")

check(
    all(r.get("collection_status") == "PENDING" for r in collection),
    "Physical collection remains pending"
)

check(
    all(r.get("height_verified", "").lower() == "false"
        for r in collection),
    "Physical collection height remains unverified"
)

print()
print("PIPELINE SUMMARY")
print("Report schema:", report.get("report_schema_version"))
print("Predictions:", len(predictions))
print("Validation records:", len(validation))
print("Protocols:", len(protocols))
print("Physical collection records:", len(collection))
print("Physical review records:", len(review))
print("Quality records:", len(quality))
print("Verified physical references:", sum(
    r.get("reference_status", "").lower() == "verified"
    for r in validation
))

print()
print("STAGE 15A: PIPELINE INTEGRITY AUDIT PASSED")

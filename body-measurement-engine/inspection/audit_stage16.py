import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent

def read_csv(path):
    if not path.exists():
        raise AssertionError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("[PASS]", message)

predictions = read_csv(ROOT / "outputs/geometric_predictions.csv")
collection = read_csv(ROOT / "validation/physical_measurement_collection_stage16.csv")
review = read_csv(ROOT / "validation/physical_measurement_review_stage16.csv")
quality = read_csv(ROOT / "validation/measurement_quality_report_stage16.csv")
validation = read_csv(ROOT / "validation/measurement_validation.csv")

report_path = ROOT / "outputs/stage15b_traceability/body_measurement_report.json"
with report_path.open(encoding="utf-8") as f:
    report = json.load(f)

check(len(predictions) == 10, "10 geometric predictions exported")
check(len(collection) == 8, "8 physical collection records")
check(len(review) == 8, "8 physical review records")
check(len(quality) == 8, "8 repeatability records")

check(
    all(r["height_status"] == "UNVERIFIED" for r in predictions),
    "Prediction height status remains UNVERIFIED",
)
check(
    all(r["height_verified"].lower() == "false" for r in collection),
    "Collection height remains unverified",
)
check(
    all(r["collection_status"] == "PENDING" for r in collection),
    "Physical collection remains pending",
)
check(
    all(not any(r.get(k, "").strip() for k in
                ("repeat_1_cm", "repeat_2_cm", "repeat_3_cm"))
        for r in collection),
    "No physical readings were entered",
)
check(
    all(r["review_status"] == "INCOMPLETE_READINGS" for r in review),
    "All production review records remain incomplete",
)
check(
    all(r["quality_status"] == "INCOMPLETE_READINGS" for r in quality),
    "All production repeatability records remain incomplete",
)
check(
    all(r["height_verified"].lower() == "false" for r in predictions),
    "Prediction provenance remains unverified",
)
check(
    not any(r.get("reference_status", "").strip().lower() == "verified"
            for r in validation),
    "No physical reference has been marked verified",
)
check(
    report["calibration"]["height_calibration_verified"] is False,
    "Traceability report confirms unverified height calibration",
)
check(
    all(r["protocol_status"] == "PROVISIONAL" for r in collection),
    "All collected measurement protocols remain provisional",
)

print("\nSTAGE 16E INTEGRATED AUDIT: PASSED")
print("Accuracy status: NOT YET ESTABLISHED")
print("Physical tape collection: STILL REQUIRED")

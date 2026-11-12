import csv
import math
import statistics
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "validation" / "height_calibration_session_stage17.csv"
OUTPUT = ROOT / "validation" / "stage17b_height_audit.csv"

MAX_READING_SPREAD_CM = 0.5


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and result > 0 else None
    except (TypeError, ValueError):
        return None


def main():
    if not INPUT.exists():
        raise SystemExit(f"Missing input file: {INPUT}")

    with INPUT.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {
            "subject_id",
            "height_reading_1_cm",
            "height_reading_2_cm",
            "height_reading_3_cm",
            "actual_height_cm",
            "measurement_method",
            "measured_at",
            "measuring_equipment",
            "measurement_notes",
            "verification_status",
        }

        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            missing = required - set(reader.fieldnames or [])
            raise SystemExit(f"CSV schema invalid. Missing columns: {sorted(missing)}")

        rows = list(reader)

    if len(rows) != 1:
        raise SystemExit(
            f"Expected exactly one subject record; found {len(rows)}."
        )

    row = rows[0]
    checks = []

    def add(name, passed, details):
        checks.append({
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        })

    subject = row["subject_id"].strip()
    status = row["verification_status"].strip().upper()
    method = row["measurement_method"].strip()
    equipment = row["measuring_equipment"].strip()
    measured_at = row["measured_at"].strip()
    notes = row["measurement_notes"].strip()

    readings = [
        number(row["height_reading_1_cm"]),
        number(row["height_reading_2_cm"]),
        number(row["height_reading_3_cm"]),
    ]

    readings_valid = all(value is not None for value in readings)
    add(
        "Subject ID present",
        bool(subject),
        f"subject_id={subject!r}",
    )
    add(
        "Three positive numeric readings",
        readings_valid,
        f"readings_cm={readings}",
    )

    median_value = statistics.median(readings) if readings_valid else None
    recorded_height = number(row["actual_height_cm"])

    median_matches = (
        median_value is not None
        and recorded_height is not None
        and math.isclose(median_value, recorded_height, abs_tol=0.01)
    )
    add(
        "Recorded height matches median",
        median_matches,
        f"calculated_median={median_value}; recorded_height={recorded_height}",
    )

    spread = max(readings) - min(readings) if readings_valid else None
    spread_ok = spread is not None and spread <= MAX_READING_SPREAD_CM
    add(
        "Reading spread within screening threshold",
        spread_ok,
        f"spread_cm={spread}; threshold_cm={MAX_READING_SPREAD_CM}",
    )

    synthetic = status == "TEST_ONLY"
    pending_review = status == "PENDING_REVIEW"

    if synthetic:
        add(
            "Synthetic test data clearly labelled",
            method == "SYNTHETIC_TEST_DATA"
            and "synthetic" in notes.lower(),
            f"method={method!r}; notes={notes!r}",
        )
        add(
            "Synthetic data excluded from production calibration",
            True,
            "TEST_ONLY records are never eligible for production calibration.",
        )
        production_eligible = False

    elif pending_review:
        try:
            date.fromisoformat(measured_at)
            valid_date = True
        except ValueError:
            valid_date = False

        metadata_ok = (
            bool(subject)
            and bool(method)
            and method != "SYNTHETIC_TEST_DATA"
            and valid_date
            and bool(equipment)
            and bool(notes)
        )
        add(
            "Physical measurement metadata complete",
            metadata_ok,
            f"method={method!r}; date={measured_at!r}; "
            f"equipment={equipment!r}; notes_present={bool(notes)}",
        )
        add(
            "Height remains pending manual review",
            True,
            "The script does not independently verify physical measurements.",
        )
        production_eligible = False

    else:
        add(
            "Recognized verification status",
            False,
            f"Unsupported status: {status!r}. Use TEST_ONLY or PENDING_REVIEW.",
        )
        production_eligible = False

    passed = sum(item["status"] == "PASS" for item in checks)
    failed = sum(item["status"] == "FAIL" for item in checks)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["check", "status", "details"]
        )
        writer.writeheader()
        writer.writerows(checks)

    print("\nSTAGE 17B HEIGHT AUDIT")
    print("=" * 65)
    print(f"Input: {INPUT}")
    print(f"Subject: {subject}")
    print(f"Verification status: {status}")
    print(f"Calculated median: {median_value} cm")
    print(f"Reading spread: {spread} cm")
    print(f"Production calibration eligible: {production_eligible}")
    print("\nAUDIT CHECKS")

    for item in checks:
        print(
            f"{item['status']:4s}  {item['check']}: {item['details']}"
        )

    print(f"\nChecks passed: {passed}")
    print(f"Checks failed: {failed}")
    print(f"Audit report: {OUTPUT}")

    if failed:
        print("\nSTAGE 17B AUDIT: FAILED")
        raise SystemExit(1)

    print("\nSTAGE 17B AUDIT: PASSED")
    if synthetic:
        print("TEST DATA ONLY — physical height verification remains pending.")
    else:
        print("MANUAL REVIEW REQUIRED — height is not automatically verified.")


if __name__ == "__main__":
    main()

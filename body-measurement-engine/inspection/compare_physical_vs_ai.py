import csv
import json
import statistics
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]

PHYSICAL_FILE = ROOT / "validation" / "body_measurements_readings.csv"
REPORT_FILE = ROOT / "outputs" / "stage15b_traceability" / "body_measurement_report.json"

OUTPUT_CSV = ROOT / "validation" / "stage18_measurement_comparison.csv"
OUTPUT_JSON = ROOT / "validation" / "stage18_measurement_comparison_summary.json"


def find_key(obj, key):
    """Find a dictionary key recursively."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]

        for value in obj.values():
            result = find_key(value, key)
            if result is not None:
                return result

    elif isinstance(obj, list):
        for value in obj:
            result = find_key(value, key)
            if result is not None:
                return result

    return None


def load_physical_readings():
    records = {}

    with PHYSICAL_FILE.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required = {
            "Body Part",
            "Side",
            "Reading 1 (cm)",
            "Reading 2 (cm)",
            "Reading 3 (cm)",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                f"Physical CSV schema mismatch. Found: {reader.fieldnames}"
            )

        for row in reader:
            values = [
                float(row["Reading 1 (cm)"]),
                float(row["Reading 2 (cm)"]),
                float(row["Reading 3 (cm)"]),
            ]

            if any(value <= 0 for value in values):
                raise ValueError(f"Non-positive physical reading: {row}")

            key = (
                row["Body Part"].strip().lower(),
                row["Side"].strip().lower(),
            )

            if key in records:
                raise ValueError(f"Duplicate physical measurement: {key}")

            records[key] = {
                "readings": values,
                "median_cm": statistics.median(values),
                "spread_cm": max(values) - min(values),
            }

    return records


def get_ai_measurement(limbs, limb_key, measurement_key):
    """Retrieve a specific AI measurement from the anatomical report."""
    if limb_key not in limbs:
        raise ValueError(f"Missing AI limb record: {limb_key}")

    measurement = limbs[limb_key].get(measurement_key)

    if not isinstance(measurement, dict):
        raise ValueError(
            f"Missing {measurement_key} for {limb_key}"
        )

    value = measurement.get("perimeter_cm")

    if value is None:
        raise ValueError(
            f"Missing perimeter_cm for {limb_key}/{measurement_key}"
        )

    value = float(value)

    if value <= 0:
        raise ValueError(
            f"Invalid AI measurement for {limb_key}: {value}"
        )

    return value


def add_comparison(
    rows,
    name,
    side,
    physical,
    ai,
    physical_location,
    ai_location,
    method,
):
    if physical is None or ai is None:
        raise ValueError(f"Missing measurement for {name} ({side})")

    error = abs(ai - physical)
    percentage = (error / physical) * 100

    rows.append({
        "measurement": name,
        "side": side,
        "physical_location": physical_location,
        "ai_location": ai_location,
        "physical_median_cm": round(physical, 3),
        "ai_measurement_cm": round(ai, 3),
        "absolute_error_cm": round(error, 3),
        "percentage_error": round(percentage, 3),
        "ai_selection_method": method,
        "comparison_status": "MATCHED",
    })


def main():
    if not PHYSICAL_FILE.exists():
        raise FileNotFoundError(PHYSICAL_FILE)

    if not REPORT_FILE.exists():
        raise FileNotFoundError(
            f"Stage 15B report not found: {REPORT_FILE}"
        )

    with REPORT_FILE.open(encoding="utf-8") as file:
        report = json.load(file)

    physical = load_physical_readings()
    rows = []

    limb_section = find_key(report, "anatomical_limb_measurements")

    if not isinstance(limb_section, dict):
        raise ValueError("Could not find anatomical_limb_measurements.")

    limbs = limb_section.get("measurements", {})

    if not isinstance(limbs, dict):
        raise ValueError("Limb measurements dictionary is missing.")

    # 1. Upper arms: physical midpoint vs AI midpoint.
    for side in ("right", "left"):
        physical_key = ("upper arm", side)
        limb_key = f"{side}_upper_arm"

        if physical_key not in physical:
            raise ValueError(f"Missing physical upper-arm record: {side}")

        ai = get_ai_measurement(
            limbs, limb_key, "midpoint_girth"
        )

        add_comparison(
            rows=rows,
            name="upper_arm",
            side=side,
            physical=physical[physical_key]["median_cm"],
            ai=ai,
            physical_location="Upper-arm midpoint",
            ai_location="Shoulder-to-elbow axis midpoint",
            method="midpoint_girth",
        )

    # 2. Forearms: physical midpoint vs AI midpoint.
    # IMPORTANT: Do not use maximum_observed_girth here.
    for side in ("right", "left"):
        physical_key = ("forearm", side)
        limb_key = f"{side}_forearm"

        if physical_key not in physical:
            raise ValueError(f"Missing physical forearm record: {side}")

        ai = get_ai_measurement(
            limbs, limb_key, "midpoint_girth"
        )

        add_comparison(
            rows=rows,
            name="forearm",
            side=side,
            physical=physical[physical_key]["median_cm"],
            ai=ai,
            physical_location="Forearm midpoint",
            ai_location="Elbow-to-wrist axis midpoint",
            method="midpoint_girth",
        )

    # 3. Calves: physical widest point vs AI maximum girth.
    for side in ("right", "left"):
        physical_key = ("maximum calf", side)
        limb_key = f"{side}_calf"

        if physical_key not in physical:
            raise ValueError(f"Missing physical calf record: {side}")

        ai = get_ai_measurement(
            limbs, limb_key, "maximum_observed_girth"
        )

        add_comparison(
            rows=rows,
            name="calf",
            side=side,
            physical=physical[physical_key]["median_cm"],
            ai=ai,
            physical_location="Maximum calf circumference",
            ai_location="Maximum AI girth within fractions 0.20-0.80",
            method="maximum_observed_girth",
        )

    # 4. Thighs: retain predictions without assigning anatomical sides.
    thigh = find_key(report, "upper_thigh")

    if not isinstance(thigh, dict):
        raise ValueError("Could not find upper_thigh report section.")

    for prediction_key in (
        "positive_x_side_perimeter_cm",
        "negative_x_side_perimeter_cm",
    ):
        prediction = thigh.get(prediction_key)

        if prediction is None:
            raise ValueError(f"Missing thigh prediction: {prediction_key}")

        rows.append({
            "measurement": "upper_thigh",
            "side": prediction_key.replace(
                "_side_perimeter_cm", ""
            ),
            "physical_location": "Not established",
            "ai_location": "Provisional upper-thigh cross-section",
            "physical_median_cm": "",
            "ai_measurement_cm": round(float(prediction), 3),
            "absolute_error_cm": "",
            "percentage_error": "",
            "ai_selection_method": "upper_thigh_cross_section",
            "comparison_status": "PROVISIONAL_NOT_SCORED",
        })

    # Save detailed comparison.
    fieldnames = [
        "measurement",
        "side",
        "physical_location",
        "ai_location",
        "physical_median_cm",
        "ai_measurement_cm",
        "absolute_error_cm",
        "percentage_error",
        "ai_selection_method",
        "comparison_status",
    ]

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    matched = [
        row for row in rows
        if row["comparison_status"] == "MATCHED"
    ]

    if not matched:
        raise ValueError("No matched measurements available for evaluation.")

    mae = statistics.mean(
        row["absolute_error_cm"] for row in matched
    )

    mean_percentage_error = statistics.mean(
        row["percentage_error"] for row in matched
    )

    summary = {
        "stage": "18D",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report_source": str(REPORT_FILE.relative_to(ROOT)),
        "physical_source": str(PHYSICAL_FILE.relative_to(ROOT)),
        "matched_measurement_count": len(matched),
        "provisional_thigh_count": 2,
        "mean_absolute_error_cm": round(mae, 3),
        "mean_absolute_percentage_error": round(
            mean_percentage_error, 3
        ),
        "measurement_definitions": {
            "upper_arm": "Physical midpoint vs AI midpoint girth",
            "forearm": "Physical midpoint vs AI midpoint girth",
            "calf": "Physical widest point vs AI maximum girth",
            "upper_thigh": "Provisional; excluded from accuracy metrics",
        },
        "thigh_status": "EXCLUDED_FROM_ACCURACY_METRICS",
        "limitations": [
            "Only one subject has been evaluated.",
            "Physical readings are user-supplied and not independently authenticated.",
            "Anatomical location correspondence is based on the documented measurement protocol.",
            "Calf maximum location correspondence still requires direct anatomical confirmation.",
            "Forearm maximum girth is not compared against physical midpoint readings.",
            "Thigh side mapping and anatomical level matching remain unconfirmed.",
            "Global height calibration does not correct local geometry errors.",
            "This comparison does not establish population-level accuracy.",
        ],
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 18D — CORRECTED PHYSICAL VS AI COMPARISON")
    print("=" * 65)

    for row in rows:
        if row["comparison_status"] == "MATCHED":
            print(
                f'{row["measurement"]:12} {row["side"]:6} '
                f'Physical={row["physical_median_cm"]:>7} cm  '
                f'AI={row["ai_measurement_cm"]:>7} cm  '
                f'Error={row["absolute_error_cm"]:>6} cm  '
                f'({row["percentage_error"]}%)'
            )
            print(
                f'  Physical location: {row["physical_location"]}'
            )
            print(
                f'  AI location:       {row["ai_location"]}'
            )
        else:
            print(
                f'{row["measurement"]:12} {row["side"]:28} '
                f'AI={row["ai_measurement_cm"]:>7} cm  '
                f'[PROVISIONAL — NOT SCORED]'
            )

    print("\nCORRECTED VALIDATION SUMMARY")
    print("-" * 45)
    print(f"Matched comparisons: {len(matched)}")
    print(f"Mean absolute error: {mae:.3f} cm")
    print(f"Mean percentage error: {mean_percentage_error:.3f}%")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"JSON: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()

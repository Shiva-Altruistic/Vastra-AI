from pathlib import Path
import csv
import math
import statistics

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "body-measurement-engine/validation/chest_measurements.csv"
OUTPUT = ROOT / "body-measurement-engine/validation/chest_evaluation_report.csv"

records = []

with INPUT.open(newline="") as f:
    for row in csv.DictReader(f):
        if not row["reference_cm"].strip():
            continue

        predicted = float(row["predicted_cm"])
        reference = float(row["reference_cm"])

        if predicted <= 0 or reference <= 0:
            raise ValueError(f"Invalid measurement for {row['subject_id']}")

        error = predicted - reference

        records.append({
            "subject_id": row["subject_id"],
            "predicted_cm": predicted,
            "reference_cm": reference,
            "signed_error_cm": error,
            "absolute_error_cm": abs(error),
            "percentage_error": abs(error) / reference * 100,
        })

if not records:
    raise SystemExit(
        "No reference measurements found. Add actual tape measurements "
        "to reference_cm before evaluating."
    )

errors = [r["signed_error_cm"] for r in records]
absolute_errors = [abs(e) for e in errors]

mae = statistics.mean(absolute_errors)
bias = statistics.mean(errors)
rmse = math.sqrt(statistics.mean(e ** 2 for e in errors))
mape = statistics.mean(r["percentage_error"] for r in records)

with OUTPUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("\nCHEST DATASET EVALUATION")
print(f"Validated subjects: {len(records)}")
print(f"MAE:                 {mae:.2f} cm")
print(f"Bias:               {bias:+.2f} cm")
print(f"RMSE:                {rmse:.2f} cm")
print(f"MAPE:                {mape:.2f}%")
print(f"Maximum error:       {max(absolute_errors):.2f} cm")
print(f"\nReport saved: {OUTPUT}")

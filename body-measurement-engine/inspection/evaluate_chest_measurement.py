import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.measurement_validator import evaluate_measurement

parser = argparse.ArgumentParser()
parser.add_argument("--predicted-cm", type=float, required=True)
parser.add_argument("--reference-cm", type=float, required=True)
args = parser.parse_args()

result = evaluate_measurement(
    predicted_cm=args.predicted_cm,
    reference_cm=args.reference_cm,
)

print("\nCHEST MEASUREMENT VALIDATION")
print(f"Predicted:              {result['predicted_cm']:.2f} cm")
print(f"Tape reference:         {result['reference_cm']:.2f} cm")
print(f"Signed error:           {result['signed_error_cm']:+.2f} cm")
print(f"Absolute error:         {result['absolute_error_cm']:.2f} cm")
print(f"Absolute percentage:    {result['absolute_percentage_error']:.2f}%")

output = ROOT / "body-measurement-engine" / "inspection" / "chest_accuracy_result.json"

with output.open("w") as f:
    json.dump(result, f, indent=2)

print(f"\nSaved: {output}")

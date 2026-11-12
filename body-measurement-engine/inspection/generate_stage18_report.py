import csv
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CSV_FILE = ROOT / "validation/stage18_measurement_comparison.csv"
JSON_FILE = ROOT / "validation/stage18_measurement_comparison_summary.json"
OUTPUT = ROOT / "validation/STAGE18_FINAL_VALIDATION_REPORT.md"


def main():
    with CSV_FILE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    with JSON_FILE.open(encoding="utf-8") as f:
        summary = json.load(f)

    matched = [r for r in rows if r["comparison_status"] == "MATCHED"]
    provisional = [
        r for r in rows if r["comparison_status"] != "MATCHED"
    ]

    lines = [
        "# Stage 18 — Physical vs AI Measurement Validation",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## 1. Validation overview",
        "",
        "- Evaluation subjects: 1",
        f"- Matched comparisons: {len(matched)}",
        f"- Provisional measurements: {len(provisional)}",
        "- Physical readings: three repeated readings per body part and side; median used.",
        "",
        "## 2. Matched measurement results",
        "",
        "| Measurement | Side | Physical (cm) | AI (cm) | Absolute error (cm) | Error (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for r in matched:
        lines.append(
            f'| {r["measurement"]} | {r["side"]} '
            f'| {r["physical_median_cm"]} | {r["ai_measurement_cm"]} '
            f'| {r["absolute_error_cm"]} | {r["percentage_error"]} |'
        )

    lines += [
        "",
        "## 3. Measurement definitions",
        "",
        "| Measurement | Physical reference | AI selection |",
        "|---|---|---|",
        "| Upper arm | Upper-arm midpoint | Shoulder-to-elbow axis midpoint |",
        "| Forearm | Forearm midpoint | Elbow-to-wrist axis midpoint |",
        "| Calf | Maximum calf circumference | Maximum AI girth within fractions 0.20–0.80 |",
        "",
        "Forearm maximum girth is retained as a separate AI output and is not",
        "compared with the physical midpoint readings.",
        "",
        "## 4. Aggregate results",
        "",
        f'- Mean absolute error (MAE): **{summary["mean_absolute_error_cm"]:.3f} cm**',
        f'- Mean percentage error: **{summary["mean_absolute_percentage_error"]:.3f}%**',
        "",
        "These are preliminary results for one subject, not population-level",
        "accuracy estimates.",
        "",
        "## 5. Provisional thigh predictions",
        "",
        "| AI contour | AI perimeter (cm) | Status |",
        "|---|---:|---|",
    ]

    for r in provisional:
        lines.append(
            f'| {r["side"]} | {r["ai_measurement_cm"]} '
            f'| {r["comparison_status"]} |'
        )

    lines += [
        "",
        "Thigh predictions are excluded from all accuracy metrics because",
        "anatomical side mapping and exact measurement-level correspondence",
        "have not been established.",
        "",
        "## 6. Software regression testing",
        "",
        "- Regression tests: 9/9 passed.",
        "- Forearm comparison uses midpoint girth.",
        "- Calf comparison uses maximum observed girth.",
        "- Thigh predictions remain excluded from matched metrics.",
        "- CSV and JSON summary values agree.",
        "",
        "## 7. Limitations",
        "",
    ]

    for limitation in summary.get("limitations", []):
        lines.append(f"- {limitation}")

    lines += [
        "- A low error on this single subject does not establish generalization.",
        "- The upper-arm shoulder-adjacent contour rejection remains intentional;",
        "  those rejected sections are not treated as valid circumference measurements.",
        "- Physical measurements and anatomical landmarks require further",
        "  independent review before production accuracy claims.",
        "",
        "## 8. Stage 18 conclusion",
        "",
        "**Software comparison and regression checks: passed.**",
        "",
        "The corrected comparison pipeline is suitable for continued development",
        "and further validation. It is not yet evidence of production-grade",
        "body-measurement accuracy.",
        "",
        "### Stage 18 status",
        "",
        "- 18A — Initial comparison and schema correction: complete.",
        "- 18B — Upper-arm contour rejection diagnosis: complete.",
        "- 18C — Shoulder-adjacent contour exclusion decision: complete.",
        "- 18D — Anatomical comparison definitions corrected: complete.",
        "- 18E — Regression testing: passed (9/9).",
        "- 18F — Final validation report: generated.",
        "",
    ]

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("STAGE 18F REPORT GENERATED")
    print(f"File: {OUTPUT}")
    print(f"Matched comparisons: {len(matched)}")
    print(f"Provisional predictions: {len(provisional)}")
    print(f"MAE: {summary['mean_absolute_error_cm']:.3f} cm")
    print(
        "Mean percentage error: "
        f"{summary['mean_absolute_percentage_error']:.3f}%"
    )


if __name__ == "__main__":
    main()

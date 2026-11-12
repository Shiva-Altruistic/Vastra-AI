import argparse
import json
from pathlib import Path

from measurement_engine.anatomical_measurement_extractor import (
    extract_anatomical_measurements,
    save_measurement_report,
)


def main():
    parser = argparse.ArgumentParser(
        description="Extract anatomical-position measurements from limb profiles."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)

    profile_data = json.loads(input_path.read_text(encoding="utf-8"))
    report = extract_anatomical_measurements(profile_data)

    json_path = output_dir / "anatomical_measurements.json"
    csv_path = output_dir / "anatomical_measurements.csv"

    save_measurement_report(report, json_path, csv_path)

    print("\n" + "=" * 65)
    print("ANATOMICAL MEASUREMENT EXTRACTION")
    print("=" * 65)

    for limb_name, data in report["measurements"].items():
        print(f"\n{limb_name.upper()}")
        print(f"Status: {data['status']}")
        print(
            f"Valid sections: {data['valid_sections']}/"
            f"{data['sampled_sections']}"
        )

        for key in ("midpoint_girth", "maximum_observed_girth"):
            measurement = data.get(key)

            if not measurement:
                continue

            print(f"{key}:")
            print(f"  Status: {measurement['status']}")

            if measurement.get("perimeter_cm") is not None:
                print(
                    f"  Perimeter: "
                    f"{measurement['perimeter_cm']:.2f} cm"
                )

            fraction = measurement.get(
                "target_fraction", measurement.get("fraction")
            )
            if fraction is not None:
                print(f"  Axis fraction: {fraction:.3f}")

    print("\nBILATERAL COMPARISONS")
    for name, comparison in report["bilateral_comparisons"].items():
        print(f"\n{name}: {comparison['status']}")

        if comparison.get("percentage_difference") is not None:
            print(
                f"  Difference: "
                f"{comparison['absolute_difference_cm']:.2f} cm "
                f"({comparison['percentage_difference']:.2f}%)"
            )

    print("\nAnatomical validation: NOT_TAPE_VALIDATED")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()

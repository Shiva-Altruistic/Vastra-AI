from __future__ import annotations

import argparse
from pathlib import Path

from measurement_engine.io.sam3d_adapter import load_sam3d_output
from measurement_engine.calibration import calibrate_from_height
from measurement_engine.limb_tracker import (
    track_limb_profiles,
    save_limb_profiles,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--height-cm", type=float, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    body = load_sam3d_output(args.input)
    calibration = calibrate_from_height(body.mesh, args.height_cm)

    result = track_limb_profiles(
        mesh=body.mesh,
        keypoints=body.aligned_keypoints,
        scale_cm_per_unit=calibration.cm_per_model_unit,
    )

    output_dir = Path(args.output)
    json_path, csv_path = save_limb_profiles(result, output_dir)

    print("\n" + "=" * 68)
    print("POSE-AWARE LIMB MEASUREMENT PROFILES")
    print("=" * 68)
    print(f"Height calibration: {args.height_cm:.2f} cm")
    print(f"Scale: {calibration.cm_per_model_unit:.4f} cm/unit")

    for name, data in result["limbs"].items():
        print(f"\n{name.upper()}")
        print(f"Status: {data['status']}")
        print(
            f"Accepted sections: {data['accepted_sections']}/"
            f"{data['sampled_sections']}"
        )
        if data["mean_perimeter_cm"] is not None:
            print(f"Mean perimeter: {data['mean_perimeter_cm']:.2f} cm")
            print(
                f"Range: {data['min_perimeter_cm']:.2f}–"
                f"{data['max_perimeter_cm']:.2f} cm"
            )

    print("\nSaved:")
    print(json_path)
    print(csv_path)
    print("\nAll outputs are geometric profiles, not tape-validated measurements.")


if __name__ == "__main__":
    main()

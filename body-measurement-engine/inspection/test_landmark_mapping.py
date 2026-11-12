import sys
from pathlib import Path

import numpy as np

# Resolve project directories
ENGINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ENGINE_ROOT.parent
SRC_ROOT = ENGINE_ROOT / "src"
DATA_PATH = PROJECT_ROOT / "outputs" / "person_person_0.npz"

# Make measurement_engine importable
sys.path.insert(0, str(SRC_ROOT))

from measurement_engine.landmarks.mhr70_mapping import (
    MHR70_NAMES,
    MHR70_INDEX,
    validate_mhr70,
    get_body_landmarks,
)

def main():
    print("=" * 60)
    print("SAM 3D BODY LANDMARK MAPPING TEST")
    print("=" * 60)

    print(f"Engine root: {ENGINE_ROOT}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"NPZ file: {DATA_PATH}")

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"SAM 3D output not found: {DATA_PATH}\n"
            "Check that outputs/person_person_0.npz exists."
        )

    with np.load(DATA_PATH, allow_pickle=False) as data:
        if "pred_keypoints_3d" not in data:
            raise KeyError(
                f"'pred_keypoints_3d' missing. Available keys: {data.files}"
            )

        keypoints = np.asarray(data["pred_keypoints_3d"])

    print(f"\nKeypoint shape: {keypoints.shape}")
    print(f"Landmark names: {len(MHR70_NAMES)}")
    print(f"Unique landmark names: {len(set(MHR70_NAMES))}")

    validate_mhr70(keypoints)

    if len(MHR70_NAMES) != 70 or len(MHR70_INDEX) != 70:
        raise ValueError("Expected exactly 70 uniquely mapped landmarks.")

    print("\nValidation: PASSED")
    print("All 70 landmarks have valid finite coordinates.")

    print("\nImportant body landmarks:")
    landmarks = get_body_landmarks(keypoints)

    for name, coordinates in landmarks.items():
        print(
            f"{name:20s}: "
            f"X={coordinates[0]: .5f}, "
            f"Y={coordinates[1]: .5f}, "
            f"Z={coordinates[2]: .5f}"
        )

    print("\n" + "=" * 60)
    print("LANDMARK MAPPING TEST: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()

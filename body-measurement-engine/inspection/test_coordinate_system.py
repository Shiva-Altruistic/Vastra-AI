from pathlib import Path
import sys

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ENGINE_ROOT.parent

sys.path.insert(0, str(ENGINE_ROOT / "src"))

from measurement_engine.io.sam3d_adapter import load_sam3d_output
from measurement_engine.landmarks.mhr70_mapping import (
    MHR70_INDEX,
    BODY_LANDMARKS,
)


def main():
    npz_path = PROJECT_ROOT / "outputs" / "person_person_0.npz"
    result = load_sam3d_output(npz_path)

    points = result.aligned_keypoints
    extents = result.mesh.extents

    def point(name):
        return points[BODY_LANDMARKS[name]]

    print("=" * 65)
    print("BODY COORDINATE SYSTEM DIAGNOSTICS")
    print("=" * 65)

    print("\n1. MESH AXIS EXTENTS")
    for axis, name in enumerate(["X", "Y", "Z"]):
        print(f"{name}-axis extent: {extents[axis]:.5f}")

    print(f"Largest axis: {['X', 'Y', 'Z'][int(np.argmax(extents))]}")

    print("\n2. VERTICAL LANDMARK PROGRESSION")

    landmarks = [
        ("nose", points[MHR70_INDEX["nose"]]),
        ("neck", point("neck")),
        ("left_shoulder", point("left_shoulder")),
        ("left_hip", point("left_hip")),
        ("left_knee", point("left_knee")),
        ("left_ankle", point("left_ankle")),
    ]

    for name, coordinates in landmarks:
        print(f"{name:20s}: {coordinates}")

    y_values = [coordinates[1] for _, coordinates in landmarks]
    descending = all(
        y_values[i] > y_values[i + 1]
        for i in range(len(y_values) - 1)
    )

    print("Y-axis vertical progression:", descending)

    print("\n3. LEFT-RIGHT LANDMARK CHECK")

    pairs = [
        ("shoulder", "left_shoulder", "right_shoulder"),
        ("hip", "left_hip", "right_hip"),
        ("knee", "left_knee", "right_knee"),
        ("ankle", "left_ankle", "right_ankle"),
    ]

    for label, left_name, right_name in pairs:
        left = point(left_name)
        right = point(right_name)

        print(
            f"{label:12s}: "
            f"left X={left[0]:.5f}, "
            f"right X={right[0]:.5f}, "
            f"difference={left[0] - right[0]:.5f}"
        )

    consistent = all(
        point(left_name)[0] > point(right_name)[0]
        for _, left_name, right_name in pairs
    )

    print("X-axis left-right consistency:", consistent)

    print("\n4. FRONT-BACK INDICATOR")

    nose = points[MHR70_INDEX["nose"]]
    neck = point("neck")

    print("Nose Z:", nose[2])
    print("Neck Z:", neck[2])
    print("Nose minus neck Z:", nose[2] - neck[2])

    print("\n5. MESH DIMENSIONS")
    print(f"Height candidate (Y): {extents[1]:.5f}")
    print(f"Width candidate (X):  {extents[0]:.5f}")
    print(f"Depth candidate (Z):  {extents[2]:.5f}")
    print("These are model units, not calibrated centimetres.")

    print("\n6. SUMMARY")
    print("Vertical axis candidate: Y")
    print("Left-right axis candidate: X")
    print("Front-back axis candidate: Z (not yet verified)")
    print("Vertical progression:", descending)
    print("Left-right consistency:", consistent)

    print("\nCOORDINATE DIAGNOSTICS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()

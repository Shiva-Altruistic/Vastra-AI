import sys
from pathlib import Path

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "body-measurement-engine" / "src"
sys.path.insert(0, str(PACKAGE_ROOT))

from measurement_engine.torso_extractor import extract_torso_contour


NPZ_PATH = PROJECT_ROOT / "outputs" / "person_person_0.npz"
OBJ_PATH = PROJECT_ROOT / "outputs" / "person_person_0.obj"


def main():
    mesh = trimesh.load(OBJ_PATH, process=False)

    with np.load(NPZ_PATH) as data:
        raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
        translation = np.asarray(
            data["camera_translation"], dtype=float
        ).reshape(3)

    aligned = (
        raw + translation
    ) * np.array([1.0, -1.0, -1.0])

    # MHR70 indices: shoulders 5,6; hips 9,10.
    shoulder = aligned[[5, 6]].mean(axis=0)
    hip = aligned[[9, 10]].mean(axis=0)

    shoulder_center = (
        float(shoulder[1]),
        float(shoulder[0]),
        float(shoulder[2]),
    )
    hip_center = (
        float(hip[1]),
        float(hip[0]),
        float(hip[2]),
    )

    # Avoid the upper shoulder zone where arms and torso merge.
    start_y = shoulder_center[0] - 0.08
    end_y = hip_center[0] + 0.03
    levels = np.linspace(start_y, end_y, 15)

    print("\nAUTOMATED TORSO CONTOUR EXTRACTION")
    print("=" * 100)
    print("Y         LOOPS  PERIMETER  WIDTH     DEPTH     CONFIDENCE  STATUS")
    print("-" * 100)

    extracted = []

    for y in levels:
        result = extract_torso_contour(
            mesh=mesh,
            y=float(y),
            shoulder_center=shoulder_center,
            hip_center=hip_center,
        )

        if result is None:
            print(f"{y: .4f}    --      --         --        --        --          REJECTED")
            continue

        extracted.append(result)

        status = (
            "REVIEW"
            if result.confidence < 0.50
            else "CANDIDATE"
        )

        print(
            f"{result.y: .4f}    "
            f"{result.contour_count:2d}    "
            f"{result.perimeter:.4f}     "
            f"{result.width:.4f}    "
            f"{result.depth:.4f}    "
            f"{result.confidence:.3f}       "
            f"{status}"
        )

    print("-" * 100)
    print(f"Accepted candidate sections: {len(extracted)}/{len(levels)}")
    print("All dimensions are mesh units, not centimetres.")

    if extracted:
        output_dir = PROJECT_ROOT / "body-measurement-engine" / "inspection"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / "torso_contours.npz"

        np.savez_compressed(
            output_path,
            y=np.array([item.y for item in extracted]),
            points_xz=np.array(
                [item.points_xz for item in extracted],
                dtype=object,
            ),
            perimeter=np.array(
                [item.perimeter for item in extracted]
            ),
            confidence=np.array(
                [item.confidence for item in extracted]
            ),
        )

        print(f"Saved extracted contours: {output_path}")


if __name__ == "__main__":
    main()

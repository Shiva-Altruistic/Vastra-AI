from pathlib import Path
import sys

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ENGINE_ROOT.parent

sys.path.insert(0, str(ENGINE_ROOT / "src"))

from measurement_engine.io.sam3d_adapter import load_sam3d_output
from measurement_engine.landmarks.mhr70_mapping import MHR70_NAMES


def main():
    npz_path = PROJECT_ROOT / "outputs" / "person_person_0.npz"

    print("=" * 60)
    print("SAM 3D ADAPTER TEST")
    print("=" * 60)

    result = load_sam3d_output(npz_path)

    print("\n1. MESH")
    print("Vertices:", result.vertices.shape)
    print("Faces:", result.faces.shape)
    print("Bounds:\n", result.mesh.bounds)
    print("Extents:", result.mesh.extents)
    print("Watertight:", result.mesh.is_watertight)

    print("\n2. LANDMARKS")
    print("Raw keypoints:", result.raw_keypoints.shape)
    print("Aligned keypoints:", result.aligned_keypoints.shape)
    print("Camera translation:", result.camera_translation)

    print("\n3. COORDINATE FRAME DIAGNOSTICS")
    mesh_min = result.vertices.min(axis=0)
    mesh_max = result.vertices.max(axis=0)

    inside = np.all(
        (result.aligned_keypoints >= mesh_min)
        & (result.aligned_keypoints <= mesh_max),
        axis=1,
    )

    print(
        f"Landmarks inside mesh bounding box: "
        f"{inside.sum()}/70"
    )

    for index in [5, 6, 9, 10, 11, 12, 13, 14, 69]:
        point = result.aligned_keypoints[index]
        print(f"{MHR70_NAMES[index]:20s}: {point}")

    print("\n4. VALIDATION")
    assert result.vertices.ndim == 2
    assert result.faces.ndim == 2
    assert result.raw_keypoints.shape == (70, 3)
    assert result.aligned_keypoints.shape == (70, 3)
    assert np.isfinite(result.vertices).all()
    assert np.isfinite(result.aligned_keypoints).all()

    print("Adapter loading: PASSED")
    print("Array validation: PASSED")
    print("Mesh construction: PASSED")
    print("\nADAPTER TEST: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()

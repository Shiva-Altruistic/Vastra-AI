from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass
class SAM3DOutput:
    vertices: np.ndarray
    faces: np.ndarray
    raw_keypoints: np.ndarray
    aligned_keypoints: np.ndarray
    camera_translation: np.ndarray
    mesh: trimesh.Trimesh


def load_sam3d_output(npz_path: str | Path) -> SAM3DOutput:
    """Load and validate SAM 3D output."""

    npz_path = Path(npz_path)

    if not npz_path.is_file():
        raise FileNotFoundError(f"SAM 3D file not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        required = {
            "vertices",
            "faces",
            "pred_keypoints_3d",
            "camera_translation",
        }

        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"Missing NPZ fields: {sorted(missing)}")

        vertices = np.asarray(data["vertices"], dtype=np.float64)
        faces = np.asarray(data["faces"], dtype=np.int64)
        raw_keypoints = np.asarray(
            data["pred_keypoints_3d"], dtype=np.float64
        )
        camera_translation = np.asarray(
            data["camera_translation"], dtype=np.float64
        ).reshape(-1)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Invalid vertices shape: {vertices.shape}")

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Invalid faces shape: {faces.shape}")

    if raw_keypoints.shape != (70, 3):
        raise ValueError(f"Invalid keypoint shape: {raw_keypoints.shape}")

    if camera_translation.shape != (3,):
        raise ValueError(
            f"Invalid camera translation shape: {camera_translation.shape}"
        )

    for name, array in (
        ("vertices", vertices),
        ("keypoints", raw_keypoints),
        ("camera_translation", camera_translation),
    ):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains invalid numerical values")

    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Mesh is empty")

    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Mesh contains invalid face indices")

    # Coordinate conversion used by the SAM 3D demo export.
    axis_conversion = np.array([1.0, -1.0, -1.0])

    aligned_keypoints = (
        raw_keypoints + camera_translation[None, :]
    ) * axis_conversion[None, :]

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
    )

    if not np.isfinite(mesh.bounds).all():
        raise ValueError("Mesh bounds contain invalid values")

    return SAM3DOutput(
        vertices=vertices,
        faces=faces,
        raw_keypoints=raw_keypoints,
        aligned_keypoints=aligned_keypoints,
        camera_translation=camera_translation,
        mesh=mesh,
    )

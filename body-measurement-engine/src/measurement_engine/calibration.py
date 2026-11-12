from dataclasses import dataclass
import numpy as np


@dataclass
class ScaleCalibration:
    known_height_cm: float
    mesh_height_units: float
    cm_per_model_unit: float

    def to_cm(self, value):
        return float(value) * self.cm_per_model_unit

    def to_model_units(self, value_cm):
        return float(value_cm) / self.cm_per_model_unit


def calibrate_from_height(mesh, known_height_cm):
    """
    Estimate isotropic mesh scale using a known physical height.

    Assumption: mesh Y-axis represents full body height.
    This calibrates global scale; it does not correct local shape errors.
    """
    known_height_cm = float(known_height_cm)

    if not np.isfinite(known_height_cm) or not 100 <= known_height_cm <= 250:
        raise ValueError("Enter a valid height between 100 and 250 cm.")

    bounds = np.asarray(mesh.bounds, dtype=float)

    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("Invalid mesh bounds.")

    mesh_height = float(bounds[1, 1] - bounds[0, 1])

    if mesh_height <= 0:
        raise ValueError("Mesh has invalid vertical height.")

    scale = known_height_cm / mesh_height

    return ScaleCalibration(
        known_height_cm=known_height_cm,
        mesh_height_units=mesh_height,
        cm_per_model_unit=scale,
    )

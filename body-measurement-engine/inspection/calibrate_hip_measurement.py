from pathlib import Path
import sys

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.calibration import calibrate_from_height

MESH_PATH = ROOT / "outputs/person_person_0.obj"
CONTOUR_PATH = ROOT / "body-measurement-engine/inspection/selected_hip_contour.npz"

mesh = trimesh.load(MESH_PATH, process=False)

with np.load(CONTOUR_PATH) as data:
    perimeter = float(data["perimeter"])
    width = float(data["width"])
    depth = float(data["depth"])
    plane_y = float(data["y"])

print("\nHEIGHT-BASED BODY SCALE CALIBRATION")
print("=" * 55)
print(f"Mesh height: {mesh.extents[1]:.6f} model units")
print(f"Hip contour perimeter: {perimeter:.6f} model units")

height_cm = float(input("\nEnter the person's actual height in cm: "))

calibration = calibrate_from_height(mesh, height_cm)

print("\nCALIBRATION RESULT")
print("-" * 55)
print(f"Known height: {calibration.known_height_cm:.2f} cm")
print(f"Mesh height: {calibration.mesh_height_units:.6f} units")
print(f"Scale: {calibration.cm_per_model_unit:.4f} cm per model unit")

print("\nCALIBRATED GEOMETRIC CANDIDATE")
print("-" * 55)
print(f"Hip plane Y: {plane_y:.6f} model units")
print(f"Perimeter: {calibration.to_cm(perimeter):.2f} cm")
print(f"Width: {calibration.to_cm(width):.2f} cm")
print(f"Depth: {calibration.to_cm(depth):.2f} cm")

print("\nIMPORTANT:")
print("This assumes isotropic scaling from the mesh's full vertical extent.")
print("It does not correct reconstruction or anatomical contour errors.")
print("The result is an estimated geometric measurement, not a validated")
print("physical hip circumference.")

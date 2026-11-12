from pathlib import Path
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.calibration import calibrate_from_height

mesh = trimesh.load(ROOT / "outputs/person_person_0.obj", process=False)

with np.load(ROOT / "outputs/person_person_0.npz") as data:
    raw = np.asarray(data["pred_keypoints_3d"], dtype=float)
    translation = np.asarray(data["camera_translation"], dtype=float).reshape(3)

aligned = (raw + translation[None, :]) * np.array([1.0, -1.0, -1.0])

known_height_cm = 170.0
cal = calibrate_from_height(mesh, known_height_cm)

print("\nHEIGHT CALIBRATION VALIDATION")
print("=" * 65)
print(f"Mesh vertical bounds: {mesh.bounds[0,1]:.5f} to {mesh.bounds[1,1]:.5f}")
print(f"Mesh vertical extent: {mesh.extents[1]:.5f}")
print(f"Known physical height: {known_height_cm:.2f} cm")
print(f"Scale factor: {cal.cm_per_model_unit:.4f} cm/unit")

print("\nVERTICAL LANDMARK POSITIONS")
for index, name in [(0, "nose"), (69, "neck"), (5, "left shoulder"),
                    (6, "right shoulder"), (9, "left hip"),
                    (10, "right hip"), (11, "left knee"),
                    (12, "right knee"), (13, "left ankle"),
                    (14, "right ankle")]:
    y = aligned[index, 1]
    print(f"{name:16s} Y={y: .5f}  from mesh bottom={(y-mesh.bounds[0,1])*cal.cm_per_model_unit:7.2f} cm")

print("\nSCALE SENSITIVITY")
hip_perimeter_units = 1.120727
for height in [168, 169, 170, 171, 172]:
    scale = height / mesh.extents[1]
    result = hip_perimeter_units * scale
    print(f"Assumed height {height:3d} cm -> hip candidate {result:7.2f} cm")

print("\nLIMITATIONS")
print("- Height scaling assumes the reconstructed full-body extent is correct.")
print("- Landmark positions are not independent physical ground truth.")
print("- Clothing, pose, camera perspective and reconstruction errors remain.")
print("- Tape-measure validation is required before treating this as accurate.")

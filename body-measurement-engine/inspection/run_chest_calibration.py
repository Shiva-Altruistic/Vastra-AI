from pathlib import Path
import sys
import argparse
import json
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.chest_plane_calibrator import calibrate_chest_plane

parser = argparse.ArgumentParser()
parser.add_argument(
    "--height-above-hip-cm",
    type=float,
    required=True,
    help="Calibrated vertical chest-plane height above the hip midpoint."
)
parser.add_argument(
    "--person-height-cm",
    type=float,
    default=175.0,
    help="Actual person height used for mesh scale calibration."
)
args = parser.parse_args()

data = np.load(ROOT / "outputs" / "person_person_0.npz")

vertices = data["vertices"].astype(float)
faces = data["faces"].astype(np.int64)
keypoints = data["pred_keypoints_3d"].astype(float)
translation = data["camera_translation"].reshape(-1, 3)[0]

keypoints = (keypoints + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (keypoints[9] + keypoints[10]) / 2
shoulder = (keypoints[5] + keypoints[6]) / 2

mesh_height = float(vertices[:, 1].max() - vertices[:, 1].min())
scale = args.person_height_cm / mesh_height

result = calibrate_chest_plane(
    mesh=mesh,
    hip=hip,
    shoulder=shoulder,
    chest_height_above_hip_cm=args.height_above_hip_cm,
    scale_cm_per_unit=scale,
)

print("\nCHEST PLANE CALIBRATION RESULT")
print(f"Person height calibration: {args.person_height_cm:.2f} cm")
print(f"Mesh scale: {scale:.4f} cm/unit")
print(f"Requested height above hip: {args.height_above_hip_cm:.2f} cm")
print(f"Status: {result['status']}")

if "perimeter_cm" in result:
    print(f"Selected plane height: {result['selected_height_above_hip_cm']:.2f} cm")
    print(f"Perimeter: {result['perimeter_cm']:.2f} cm")
    print(f"Width: {result['width_cm']:.2f} cm")
    print(f"Depth: {result['depth_cm']:.2f} cm")
    print(f"Area: {result['area_cm2']:.2f} cm²")
    print(f"Centre deviation: {result['centre_distance_cm']:.2f} cm")
    print(f"Local perimeter spread: {result['local_perimeter_spread_cm']:.2f} cm")

print(f"Anatomical validation: {result.get('anatomical_validation', 'NOT_ESTABLISHED')}")

output = ROOT / "body-measurement-engine" / "inspection" / "chest_calibration_result.json"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w") as f:
    json.dump(result, f, indent=2)

print(f"\nSaved: {output}")

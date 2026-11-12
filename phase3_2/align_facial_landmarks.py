import numpy as np
import pandas as pd
import trimesh
import json
from pathlib import Path

ROOT = Path.cwd()
CSV = ROOT / "phase3_2/diagnostics/face_landmarks_original_coordinates.csv"
PATCH = ROOT / "phase3_2/diagnostics/face_patch/central_face_patch_r4.glb"
NPZ = ROOT / "reconstruction-api/outputs/jobs/6c15a1af-76b0-4aa8-b5fe-f19592ab5327/sam_output/person_person_0.npz"
OUT = ROOT / "phase3_2/diagnostics/alignment"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV).set_index("landmark_index")
data = np.load(NPZ)

# MediaPipe 2D correspondences.
mp = {
    "nose": df.loc[1, ["original_x_px", "original_y_px"]].to_numpy(float),
    "left_eye": df.loc[[33, 133], ["original_x_px", "original_y_px"]].mean().to_numpy(float),
    "right_eye": df.loc[[263, 362], ["original_x_px", "original_y_px"]].mean().to_numpy(float),
}

# MHR anchor vertex indices, already verified against the production GLB.
anchor_indices = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
    "left_ear": 330,
    "right_ear": 3120,
}

vertices = data["vertices"]
patch = trimesh.load(PATCH, force="mesh", process=False)
patch_vertices = np.asarray(patch.vertices)

print("MHR and MediaPipe facial anchor comparison")
print("=" * 55)

mhr = {}
for name, idx in anchor_indices.items():
    mhr[name] = vertices[idx]
    nearest = np.linalg.norm(patch_vertices - vertices[idx], axis=1).min()
    print(
        f"{name:12s} MHR={np.round(vertices[idx], 6)} "
        f"patch_nearest_distance={nearest:.6f}"
    )

# Compare eye and nose geometry.
eye_mid = (mp["left_eye"] + mp["right_eye"]) / 2
eye_vector = mp["right_eye"] - mp["left_eye"]
eye_distance = np.linalg.norm(eye_vector)
nose_offset = mp["nose"] - eye_mid

print("\n2D reference geometry")
print("Eye midpoint:", np.round(eye_mid, 3))
print("Eye separation:", round(float(eye_distance), 3), "px")
print("Nose offset from eye midpoint:", np.round(nose_offset, 3))
print("Eye-line angle:", round(float(np.degrees(np.arctan2(
    eye_vector[1], eye_vector[0]
))), 3), "degrees")

# MHR corresponding distances.
mhr_eye_distance = np.linalg.norm(mhr["left_eye"] - mhr["right_eye"])
mhr_nose_eye_mid = np.linalg.norm(
    mhr["nose"] - (mhr["left_eye"] + mhr["right_eye"]) / 2
)

print("\nMHR reference geometry")
print("Eye separation:", round(float(mhr_eye_distance), 6), "mesh units")
print("Nose-to-eye-midpoint:", round(float(mhr_nose_eye_mid), 6), "mesh units")
print("2D eye/nose ratio:", round(float(
    np.linalg.norm(nose_offset) / eye_distance
), 6))
print("MHR eye/nose ratio:", round(float(
    mhr_nose_eye_mid / mhr_eye_distance
), 6))

# Save data for the next camera-alignment stage.
result = {
    "image_size": [963, 1280],
    "mediapipe_points": {k: v.tolist() for k, v in mp.items()},
    "mhr_anchor_indices": anchor_indices,
    "mhr_anchor_positions": {k: v.tolist() for k, v in mhr.items()},
    "mediapipe_eye_distance_px": float(eye_distance),
    "mediapipe_nose_offset_px": nose_offset.tolist(),
    "mhr_eye_distance": float(mhr_eye_distance),
    "mhr_nose_eye_mid_distance": float(mhr_nose_eye_mid),
    "mediapipe_nose_eye_ratio": float(np.linalg.norm(nose_offset) / eye_distance),
    "mhr_nose_eye_ratio": float(mhr_nose_eye_mid / mhr_eye_distance),
    "warning": "Three anchors are insufficient to validate a full 3D camera pose or identity likeness."
}

path = OUT / "initial_facial_alignment.json"
path.write_text(json.dumps(result, indent=2))
print("\nSaved:", path)
print("\nNo avatar geometry was modified.")

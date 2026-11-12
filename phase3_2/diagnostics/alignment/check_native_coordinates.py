import torch
import numpy as np
import trimesh
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()

MODEL = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
PATCH = ROOT / "phase3_2/diagnostics/face_patch/central_face_patch_r4.glb"
CSV = ROOT / "phase3_2/diagnostics/face_landmarks_original_coordinates.csv"

anchors = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
    "left_ear": 330,
    "right_ear": 3120,
}

print("Loading native MHR coordinates...")
model = torch.jit.load(str(MODEL), map_location="cpu").eval()
buffers = dict(model.named_buffers())

native_vertices = buffers[
    "character_torch.mesh.rest_vertices"
].cpu().numpy()

patch = trimesh.load(PATCH, force="mesh", process=False)
patch_vertices = np.asarray(patch.vertices)

positions = {}

print("\nNative anchor positions and patch distances")
for name, index in anchors.items():
    point = native_vertices[index]
    positions[name] = point

    distance = np.linalg.norm(patch_vertices - point, axis=1).min()

    print(
        f"{name:12s} "
        f"position={np.round(point, 5)} "
        f"patch_distance={distance:.6f}"
    )

# Native MHR facial proportions
eye_distance = np.linalg.norm(
    positions["left_eye"] - positions["right_eye"]
)

eye_midpoint = (
    positions["left_eye"] + positions["right_eye"]
) / 2

nose_distance = np.linalg.norm(
    positions["nose"] - eye_midpoint
)

print("\nNative MHR proportions")
print("Eye separation:", round(float(eye_distance), 6))
print("Nose to eye midpoint:", round(float(nose_distance), 6))
print(
    "Nose/eye ratio:",
    round(float(nose_distance / eye_distance), 6)
)

# MediaPipe reference
df = pd.read_csv(CSV).set_index("landmark_index")

nose_2d = df.loc[1, ["original_x_px", "original_y_px"]].to_numpy(float)
left_eye_2d = df.loc[[33, 133], ["original_x_px", "original_y_px"]].mean().to_numpy(float)
right_eye_2d = df.loc[[263, 362], ["original_x_px", "original_y_px"]].mean().to_numpy(float)

eye_distance_2d = np.linalg.norm(left_eye_2d - right_eye_2d)
eye_midpoint_2d = (left_eye_2d + right_eye_2d) / 2
nose_distance_2d = np.linalg.norm(nose_2d - eye_midpoint_2d)

print("\nMediaPipe reference proportions")
print("Eye separation:", round(float(eye_distance_2d), 4), "px")
print("Nose to eye midpoint:", round(float(nose_distance_2d), 4), "px")
print(
    "Nose/eye ratio:",
    round(float(nose_distance_2d / eye_distance_2d), 6)
)

print("\nPatch bounds:")
print("Min:", patch.vertices.min(axis=0))
print("Max:", patch.vertices.max(axis=0))

print("\nCoordinate comparison complete. No geometry modified.")

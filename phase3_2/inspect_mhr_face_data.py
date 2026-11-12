import numpy as np
from pathlib import Path

NPZ = Path(
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

data = np.load(NPZ, allow_pickle=True)

print("\n========== NPZ CONTENTS ==========")
for key in data.files:
    value = data[key]
    print(f"{key:25s} shape={value.shape}, dtype={value.dtype}")

vertices = data["vertices"]
faces = data["faces"]
joints = data["pred_joint_coords"]
keypoints = data["pred_keypoints_3d"]

print("\n========== MESH ==========")
print("Vertices:", vertices.shape)
print("Faces:", faces.shape)

for axis, name in enumerate(["X", "Y", "Z"]):
    values = vertices[:, axis]
    print(
        f"{name}: min={values.min():.5f}, "
        f"max={values.max():.5f}, "
        f"median={np.median(values):.5f}"
    )

print("\n========== 127 MHR JOINTS ==========")
for i, point in enumerate(joints):
    print(
        f"Joint {i:3d}: "
        f"X={point[0]: .5f}, "
        f"Y={point[1]: .5f}, "
        f"Z={point[2]: .5f}"
    )

print("\n========== 70 SAM 3D KEYPOINTS ==========")
for i, point in enumerate(keypoints):
    print(
        f"Keypoint {i:2d}: "
        f"X={point[0]: .5f}, "
        f"Y={point[1]: .5f}, "
        f"Z={point[2]: .5f}"
    )

print("\n========== OTHER CAMERA DATA ==========")
for key in ["camera_translation", "focal_length", "pred_keypoints_2d"]:
    if key in data.files:
        print(key, "=", data[key])

print("\nInspection complete. No project assets modified.")

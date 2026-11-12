import numpy as np

path = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

data = np.load(path)

for name in ["pred_keypoints_3d", "pred_keypoints_2d",
             "pred_joint_coords", "camera_translation"]:
    arr = np.asarray(data[name])
    print(f"\n{name}: shape={arr.shape}")
    print("min:", np.min(arr, axis=0))
    print("max:", np.max(arr, axis=0))

print("\nALL 70 PREDICTED 3D KEYPOINTS")
for i, point in enumerate(data["pred_keypoints_3d"]):
    print(f"{i:02d}: {point[0]: .6f}, {point[1]: .6f}, {point[2]: .6f}")

print("\nALL 70 PREDICTED 2D KEYPOINTS")
for i, point in enumerate(data["pred_keypoints_2d"]):
    print(f"{i:02d}: {point[0]: .3f}, {point[1]: .3f}")

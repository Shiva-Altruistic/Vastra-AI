import numpy as np

npz_path = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

data = np.load(npz_path)
joints = data["pred_joint_coords"]

print("Joint array shape:", joints.shape)
print("\nJoints sorted by Y coordinate (highest first):")
indices = np.argsort(joints[:, 1])[::-1]

for i in indices[:30]:
    x, y, z = joints[i]
    print(f"Joint {i:3d}: X={x: .5f}, Y={y: .5f}, Z={z: .5f}")

print("\nHead-region keypoints (70-point prediction):")
keypoints = data["pred_keypoints_3d"]
for i in range(len(keypoints)):
    x, y, z = keypoints[i]
    if y > 0.05:
        print(f"Keypoint {i:2d}: X={x: .5f}, Y={y: .5f}, Z={z: .5f}")

import numpy as np
from scipy.spatial import cKDTree

path = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

d = np.load(path)
vertices = d["original_vertices"].astype(np.float64)
keypoints = d["pred_keypoints_3d"].astype(np.float64)

names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
tree = cKDTree(vertices)

print("Original vertices:", vertices.shape)
print("Keypoints:", keypoints.shape)

for i, name in enumerate(names):
    distance, index = tree.query(keypoints[i])
    print(f"\n{name}")
    print("Keypoint:", keypoints[i])
    print("Nearest vertex index:", index)
    print("Nearest vertex:", vertices[index])
    print("Distance:", distance)

print("\nOriginal-to-exported vertex differences:")
exported = d["vertices"].astype(np.float64)
delta = exported - vertices
print("Mean translation:", delta.mean(axis=0))
print("Translation standard deviation:", delta.std(axis=0))
print("First vertex delta:", delta[0])

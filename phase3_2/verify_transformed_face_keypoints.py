import numpy as np
import trimesh
from scipy.spatial import cKDTree

npz = np.load(
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

mesh = trimesh.load(
    "avatar-viewer/public/models/person_3_rigged.glb",
    force="mesh",
    process=False
)

vertices = np.asarray(mesh.vertices)
keypoints = np.asarray(npz["pred_keypoints_3d"])
camera = np.asarray(npz["camera_translation"]).reshape(3)

C = np.diag([1.0, -1.0, -1.0])

transformed_keypoints = (keypoints + camera) @ C
tree = cKDTree(vertices)

names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]

print("TRANSFORMED KEYPOINT ALIGNMENT")
for i, name in enumerate(names):
    distance, index = tree.query(transformed_keypoints[i])
    print(f"\n{name}")
    print("Transformed keypoint:", transformed_keypoints[i])
    print("Nearest vertex index:", index)
    print("Nearest vertex:", vertices[index])
    print("Distance:", distance)

print("\nChecking vertex transformation:")
original = npz["original_vertices"]
expected = (original + camera) @ C
print("Maximum absolute difference:", np.max(np.abs(expected - vertices)))

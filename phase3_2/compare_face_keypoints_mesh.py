import numpy as np
import trimesh

npz_path = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)
glb_path = "avatar-viewer/public/models/person_3_rigged.glb"

data = np.load(npz_path)
mesh = trimesh.load(glb_path, force="mesh", process=False)

vertices = np.asarray(mesh.vertices)
keypoints = data["pred_keypoints_3d"]
camera = data["camera_translation"].reshape(-1)
names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]

print("MESH BOUNDS")
print("Min:", vertices.min(axis=0))
print("Max:", vertices.max(axis=0))

print("\nKEYPOINTS AND CAMERA TRANSLATION")
print("Camera translation:", camera)

for i, name in enumerate(names):
    point = keypoints[i]
    translated = point + camera

    d_local = np.linalg.norm(vertices - point, axis=1)
    d_translated = np.linalg.norm(vertices - translated, axis=1)

    print(f"\n{name} (index {i})")
    print("3D keypoint:", point)
    print("With camera translation:", translated)
    print("Nearest mesh distance (local):", d_local.min())
    print("Nearest mesh distance (translated):", d_translated.min())
    print("Nearest vertex (local):", vertices[d_local.argmin()])
    print("Nearest vertex (translated):", vertices[d_translated.argmin()])

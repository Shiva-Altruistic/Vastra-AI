import torch
import numpy as np
from pathlib import Path

model_path = Path("checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")
npz_path = Path(
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

model = torch.jit.load(str(model_path), map_location="cpu")
buffers = dict(model.named_buffers())

identity_basis = buffers["character_torch.blend_shape.shape_vectors"].numpy()
base = buffers["character_torch.mesh.rest_vertices"].numpy()

data = np.load(npz_path)
original_vertices = data["original_vertices"]
keypoints = data["pred_keypoints_3d"]

print("========== COORDINATE VERIFICATION ==========")
for name, arr in [
    ("MHR base mesh", base),
    ("NPZ original vertices", original_vertices),
    ("NPZ 3D keypoints", keypoints),
]:
    print(f"\n{name}:")
    print("Shape:", arr.shape)
    print("Min:", np.round(arr.min(axis=0), 4))
    print("Max:", np.round(arr.max(axis=0), 4))

print("\nBase vs NPZ original vertices:")
if base.shape == original_vertices.shape:
    print("Maximum absolute difference:",
          np.max(np.abs(base - original_vertices)))
else:
    print("Vertex counts differ; direct comparison unavailable.")

print("\n========== FACIAL KEYPOINT LOCATIONS ==========")
names = {
    0: "nose",
    1: "left_eye",
    2: "right_eye",
    3: "left_ear",
    4: "right_ear",
    63: "neck",
}

for idx, name in names.items():
    if idx < len(keypoints):
        print(name, np.round(keypoints[idx], 4))

print("\n========== IDENTITY BLENDSHAPE ANALYSIS ==========")
print("Basis shape:", identity_basis.shape)

# Use the top portion of the native MHR mesh only as a
# preliminary head-region proxy, not as a facial segmentation.
head_threshold = np.percentile(base[:, 1], 88)
head_mask = base[:, 1] >= head_threshold
body_mask = ~head_mask

print("Preliminary head proxy vertices:", head_mask.sum())
print("Remaining body vertices:", body_mask.sum())
print("Head Y threshold:", round(float(head_threshold), 4))

results = []

for i, component in enumerate(identity_basis):
    displacement = np.linalg.norm(component, axis=1)

    head_rms = np.sqrt(np.mean(displacement[head_mask] ** 2))
    body_rms = np.sqrt(np.mean(displacement[body_mask] ** 2))
    head_max = displacement[head_mask].max()

    results.append((i, head_rms, body_rms, head_max))

print("\nTop 20 identity components by head RMS displacement:")
for i, head_rms, body_rms, head_max in sorted(
    results, key=lambda x: x[1], reverse=True
)[:20]:
    print(
        f"Component {i:02d}: "
        f"head_RMS={head_rms:.6f}, "
        f"body_RMS={body_rms:.6f}, "
        f"head_max={head_max:.6f}"
    )

print("\n========== COMPLETE ==========")
print("Read-only analysis. No avatar or model files modified.")

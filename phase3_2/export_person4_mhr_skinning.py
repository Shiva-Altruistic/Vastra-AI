import torch
import numpy as np
from pathlib import Path

root = Path(".")
model_path = root / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
person4_path = root / "vastra-evaluation/vastra.npz"

output_dir = root / "vastra-evaluation/mica-output/person4_alignment"
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / "person4_mhr_skinning.npz"

print("Loading original MHR model...")
model = torch.jit.load(str(model_path), map_location="cpu")
model.eval()

print("Extracting MHR skinning data...")
with torch.no_grad():
    joint_indices, skin_weights = model.get_lbsw()

buffers = dict(model.named_buffers())

joint_indices = joint_indices.cpu().numpy()
skin_weights = skin_weights.cpu().numpy()
rest_vertices = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
faces = buffers["character_torch.mesh.faces"].cpu().numpy()
parents = buffers["character_torch.skeleton.joint_parents"].cpu().numpy()
inverse_bind_pose = buffers[
    "character_torch.linear_blend_skinning.inverse_bind_pose"
].cpu().numpy()

joint_names = np.asarray(model.get_joint_names())

print("Loading Person 4 native reconstruction...")
with np.load(person4_path) as data:
    original_vertices = data["original_vertices"].copy()
    person4_faces = data["faces"].copy()

print("\n========== VERTEX CORRESPONDENCE ==========")
print("MHR rest vertices:", rest_vertices.shape)
print("Person 4 original vertices:", original_vertices.shape)
print("MHR faces:", faces.shape)
print("Person 4 faces:", person4_faces.shape)
print("Exact face topology:", np.array_equal(faces, person4_faces))

if rest_vertices.shape != original_vertices.shape:
    raise ValueError("Vertex count mismatch. Export stopped.")

if not np.array_equal(faces, person4_faces):
    raise ValueError("Face topology mismatch. Export stopped.")

displacement = np.linalg.norm(
    rest_vertices.astype(np.float64) -
    original_vertices.astype(np.float64),
    axis=1
)

print("Mean rest-to-Person4 displacement (mm):", displacement.mean() * 1000)
print("95th percentile displacement (mm):", np.percentile(displacement, 95) * 1000)
print("Maximum displacement (mm):", displacement.max() * 1000)

print("\n========== SKINNING VALIDATION ==========")
print("Joint indices:", joint_indices.shape, joint_indices.dtype)
print("Skin weights:", skin_weights.shape, skin_weights.dtype)
print("Joint count:", len(joint_names))
print("Maximum referenced joint index:", joint_indices.max())
print("Minimum weight:", skin_weights.min())
print("Maximum weight:", skin_weights.max())

weight_sums = skin_weights.sum(axis=1)
print("Weight sums min/max:", weight_sums.min(), weight_sums.max())
print("Maximum weight-sum error:", np.abs(weight_sums - 1).max())

if joint_indices.shape != skin_weights.shape:
    raise ValueError("Joint index and weight shapes differ.")

if joint_indices.shape[0] != len(original_vertices):
    raise ValueError("Skinning vertex count does not match Person 4.")

if joint_indices.max() >= len(joint_names):
    raise ValueError("Skinning references an invalid joint.")

if not np.all(np.isfinite(skin_weights)):
    raise ValueError("Non-finite skin weights found.")

print("\nSaving validated MHR data...")
np.savez_compressed(
    output_path,
    joint_indices=joint_indices,
    skin_weights=skin_weights,
    joint_names=joint_names,
    joint_parents=parents,
    inverse_bind_pose=inverse_bind_pose,
    rest_vertices=rest_vertices,
    person4_original_vertices=original_vertices,
    faces=faces,
)

print("Saved:", output_path)
print("File size (MB):", round(output_path.stat().st_size / (1024 * 1024), 3))
print("\nEXPORT COMPLETE")

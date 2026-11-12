import argparse
import numpy as np
import torch
import trimesh
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--npz", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--joint", type=int, default=114)
parser.add_argument("--angle", type=float, default=25)
args = parser.parse_args()

# Load original personalized mesh and reconstruction data
data = np.load(args.npz)
vertices = data["vertices"].astype(np.float64)
faces = data["faces"].astype(np.int64)
joint_coords = data["pred_joint_coords"].astype(np.float64)
global_rots = data["pred_global_rots"].astype(np.float64)
cam_t = data["camera_translation"].astype(np.float64).reshape(-1)[:3]

# Load MHR skeleton and skinning data
model = torch.jit.load(args.checkpoint, map_location="cpu")
buffers = dict(model.named_buffers())

def get_buffer(suffix):
    matches = [v for k, v in buffers.items() if k.endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one buffer ending in {suffix}; found {len(matches)}"
        )
    return matches[0].cpu().numpy()

parents = get_buffer("joint_parents").astype(np.int64)
vertex_ids = get_buffer("vert_indices_flattened").astype(np.int64)
joint_ids = get_buffer("skin_indices_flattened").astype(np.int64)
weights = get_buffer("skin_weights_flattened").astype(np.float64)

joint_count = len(parents)
if not 0 <= args.joint < joint_count:
    raise ValueError(f"Joint must be between 0 and {joint_count - 1}")

if not (len(vertex_ids) == len(joint_ids) == len(weights)):
    raise RuntimeError("Skinning arrays have different lengths")

# Same coordinate conversion used by the rigged GLB exporter
C = np.diag([1.0, -1.0, -1.0])
joint_positions = (joint_coords + cam_t) @ C
joint_rotations = np.einsum("ij,njk,kl->nil", C, global_rots, C)

# Construct bind-pose global matrices
bind_global = np.repeat(np.eye(4)[None, :, :], joint_count, axis=0)
bind_global[:, :3, :3] = joint_rotations
bind_global[:, :3, 3] = joint_positions

# Derive local transforms
local = np.zeros_like(bind_global)
for i, parent in enumerate(parents):
    if parent == -1:
        local[i] = bind_global[i]
    else:
        local[i] = np.linalg.inv(bind_global[parent]) @ bind_global[i]

# Apply a controlled rotation around the selected joint's local Z axis
angle = np.deg2rad(args.angle)
delta = np.eye(4)
delta[:3, :3] = [
    [np.cos(angle), -np.sin(angle), 0],
    [np.sin(angle),  np.cos(angle), 0],
    [0,              0,             1],
]

animated_local = local.copy()
animated_local[args.joint] = local[args.joint] @ delta

# Rebuild animated global transforms, independent of joint ordering
animated_global = np.zeros_like(bind_global)
computed = set()

def build_global(i):
    if i in computed:
        return animated_global[i]

    parent = parents[i]
    if parent == -1:
        animated_global[i] = animated_local[i]
    else:
        animated_global[i] = build_global(int(parent)) @ animated_local[i]

    computed.add(i)
    return animated_global[i]

for i in range(joint_count):
    build_global(i)

# Linear blend skinning
skin_matrices = animated_global @ np.linalg.inv(bind_global)

homogeneous = np.concatenate(
    [vertices, np.ones((len(vertices), 1))], axis=1
)
deformed = np.zeros_like(vertices)

for vi, ji, weight in zip(vertex_ids, joint_ids, weights):
    transformed = skin_matrices[ji] @ homogeneous[vi]
    deformed[vi] += weight * transformed[:3]

if not np.isfinite(deformed).all():
    raise RuntimeError("Deformed mesh contains non-finite coordinates")

# Export a separate preview mesh; original assets remain untouched
mesh = trimesh.Trimesh(
    vertices=deformed,
    faces=faces,
    process=False
)

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
mesh.export(output)

displacement = np.linalg.norm(deformed - vertices, axis=1)

print("\n=== VISUAL DEFORMATION PREVIEW ===")
print(f"Joint: {args.joint}")
print(f"Rotation: {args.angle} degrees around local Z")
print(f"Vertices: {len(vertices)}")
print(f"Vertices moved: {np.count_nonzero(displacement > 1e-8)}")
print(f"Maximum displacement: {displacement.max():.8f}")
print(f"Mean displacement: {displacement.mean():.8f}")
print(f"Output: {output}")
print(f"File size: {output.stat().st_size} bytes")
print("PREVIEW EXPORT SUCCESS")

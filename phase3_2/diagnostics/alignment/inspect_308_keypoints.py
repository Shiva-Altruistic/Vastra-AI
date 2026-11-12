import torch
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path.cwd()
CKPT = ROOT / "checkpoints/sam-3d-body-dinov3/model.ckpt"
MODEL = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT = ROOT / "phase3_2/diagnostics/alignment"
OUT.mkdir(parents=True, exist_ok=True)

print("Loading checkpoint...")
checkpoint = torch.load(
    CKPT, map_location="cpu", weights_only=False, mmap=True
)
state = checkpoint.get("state_dict", checkpoint)

mapping = state["head_pose.keypoint_mapping"].float().numpy()
del checkpoint, state

print("Loading MHR model...")
model = torch.jit.load(str(MODEL), map_location="cpu").eval()
buffers = dict(model.named_buffers())

vertices = buffers["character_torch.mesh.rest_vertices"].numpy()
joints = buffers["character_torch.skeleton.joint_translation_offsets"].numpy()

template = np.concatenate([vertices, joints], axis=0)

assert mapping.shape == (308, 18566)
assert template.shape == (18566, 3)

rows = []

for i in range(308):
    weights = mapping[i]
    nz = np.flatnonzero(np.abs(weights) > 1e-10)

    # Weighted coordinate of the mapped keypoint.
    total = weights.sum()
    point = weights @ template

    vertex_indices = nz[nz < len(vertices)]
    joint_indices = nz[nz >= len(vertices)] - len(vertices)

    rows.append({
        "keypoint_index": i,
        "nonzero_count": len(nz),
        "weight_sum": float(total),
        "vertex_count": len(vertex_indices),
        "joint_count": len(joint_indices),
        "x": float(point[0]),
        "y": float(point[1]),
        "z": float(point[2]),
        "min_vertex_index": int(vertex_indices.min()) if len(vertex_indices) else -1,
        "max_vertex_index": int(vertex_indices.max()) if len(vertex_indices) else -1,
        "joint_indices": ",".join(map(str, joint_indices.tolist())),
    })

df = pd.DataFrame(rows)
csv_path = OUT / "mhr_308_keypoint_coordinates.csv"
df.to_csv(csv_path, index=False)

print("\nKeypoint rows 0–69:")
print(df.iloc[:70].to_string(index=False))

print("\nKeypoint rows 70–307:")
print(df.iloc[70:].to_string(index=False))

print("\nSaved:", csv_path)
print("\nCoordinate ranges:")
print(df[["x", "y", "z"]].describe().round(4))

print("\nRead-only inspection complete.")

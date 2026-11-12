import torch
import numpy as np
from pathlib import Path

model_path = Path(
    "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
)

model = torch.jit.load(str(model_path), map_location="cpu")
model.eval()

print("\n========== MHR JOINTS ==========")
names = model.get_joint_names()
print("Joint names type:", type(names))
print("Joint names:", names)

print("\n========== GET_LBSW METHOD ==========")
print(model.get_lbsw.schema)

print("\n========== EXTRACT SKINNING ==========")
with torch.no_grad():
    result = model.get_lbsw()

print("Result type:", type(result))

if isinstance(result, (tuple, list)):
    for i, item in enumerate(result):
        if torch.is_tensor(item):
            print(f"Output {i}: shape={tuple(item.shape)}, dtype={item.dtype}")
        else:
            print(f"Output {i}: {type(item)} {item}")
elif torch.is_tensor(result):
    print("Shape:", tuple(result.shape))
    print("Dtype:", result.dtype)
else:
    print(result)

print("\n========== MODEL TOPOLOGY ==========")
buffers = dict(model.named_buffers())
vertices = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
faces = buffers["character_torch.mesh.faces"].cpu().numpy()

print("Rest vertices:", vertices.shape)
print("Faces:", faces.shape)

print("\n========== COMPLETE ==========")

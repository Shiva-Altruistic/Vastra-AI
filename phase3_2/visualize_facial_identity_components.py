import numpy as np
import torch
import trimesh
from pathlib import Path

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT = ROOT / "phase3_2/diagnostics/component_meshes"
OUT.mkdir(parents=True, exist_ok=True)

ANCHORS = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
    "left_ear": 330,
    "right_ear": 3120,
}

COMPONENTS = [20, 21, 24, 22]
AMPLITUDE = 1.0

model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
buffers = dict(model.named_buffers())

vertices = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
faces = buffers["character_torch.mesh.faces"].cpu().numpy()
basis = buffers["character_torch.blend_shape.shape_vectors"].cpu().numpy()

# Save original head region and component deformation meshes.
head_mask = vertices[:, 1] >= np.percentile(vertices[:, 1], 88)

for component in COMPONENTS:
    displacement = basis[component] * AMPLITUDE
    deformed = vertices + displacement

    magnitude = np.linalg.norm(displacement, axis=1)

    # Save full mesh with displacement magnitude as vertex color.
    normalized = magnitude / max(magnitude.max(), 1e-12)
    colors = np.zeros((len(vertices), 4), dtype=np.uint8)
    colors[:, 0] = (255 * normalized).astype(np.uint8)
    colors[:, 1] = (80 * (1 - normalized)).astype(np.uint8)
    colors[:, 2] = 30
    colors[:, 3] = 255

    mesh = trimesh.Trimesh(
        vertices=deformed,
        faces=faces,
        vertex_colors=colors,
        process=False,
    )

    path = OUT / f"identity_component_{component:02d}.glb"
    mesh.export(path)

    # Save head-only deformation for easier inspection.
    # Retain only faces whose three vertices belong to the upper-head proxy.
    face_mask = head_mask[faces].all(axis=1)
    head_faces = faces[face_mask]

    used = np.unique(head_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))

    head_mesh = trimesh.Trimesh(
        vertices=deformed[used],
        faces=remap[head_faces],
        process=False,
    )

    head_path = OUT / f"identity_component_{component:02d}_head_proxy.glb"
    head_mesh.export(head_path)

    print(f"\nComponent {component}")
    print("Full mesh:", path)
    print("Head proxy:", head_path)
    print("Max displacement:", float(magnitude.max()))
    print("Mean displacement:", float(magnitude.mean()))

    for name, index in ANCHORS.items():
        vector = displacement[index]
        print(
            f"  {name:>10}: "
            f"dx={vector[0]: .6f}, "
            f"dy={vector[1]: .6f}, "
            f"dz={vector[2]: .6f}, "
            f"magnitude={magnitude[index]:.6f}"
        )

print("\nAll diagnostic meshes saved.")
print("Production GLB remains untouched.")

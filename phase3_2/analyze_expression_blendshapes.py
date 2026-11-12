import torch
import numpy as np
from pathlib import Path

model_path = Path("checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt")
npz_path = Path(
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)

print("Loading MHR model...")
model = torch.jit.load(str(model_path), map_location="cpu")
model.eval()

print("\n========== MODEL COUNTS ==========")
print("Identity blend shapes:", model.get_num_identity_blendshapes())
print("Face expression blend shapes:", model.get_num_face_expression_blendshapes())

print("\n========== PARAMETER NAMES ==========")
for name in model.get_parameter_names():
    print(name)

print("\n========== SAVED NPZ EXPRESSION COEFFICIENTS ==========")
data = np.load(npz_path)

expr = data["expr_params"].astype(np.float64).reshape(-1)
print("Shape:", expr.shape)
print("Min:", expr.min())
print("Max:", expr.max())
print("Mean:", expr.mean())
print("Std:", expr.std())
print("Non-zero coefficients:", np.count_nonzero(np.abs(expr) > 1e-8))
print("First 20:", np.round(expr[:20], 6))

print("\n========== EXPRESSION BLENDSHAPE ANALYSIS ==========")
buffers = dict(model.named_buffers())

basis = buffers["face_expressions_model.shape_vectors"].cpu().numpy()
base = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()

print("Expression basis:", basis.shape)
print("Base mesh:", base.shape)

# Per-expression displacement magnitude across the complete mesh.
magnitudes = np.linalg.norm(basis, axis=2)
total = np.linalg.norm(basis.reshape(72, -1), axis=1)

print("\nTop 15 expression components by total displacement:")
for i in np.argsort(total)[::-1][:15]:
    affected = magnitudes[i] > 1e-5
    print(
        f"Component {i:02d}: "
        f"total={total[i]:.6f}, "
        f"max_vertex={magnitudes[i].max():.6f}, "
        f"affected_vertices={affected.sum()}"
    )

print("\n========== TOP AFFECTED VERTEX LOCATIONS ==========")
for i in np.argsort(total)[::-1][:5]:
    top = np.argsort(magnitudes[i])[::-1][:5]
    print(f"\nComponent {i}:")
    for vertex_id in top:
        print(
            f"  vertex={vertex_id}, "
            f"displacement={magnitudes[i, vertex_id]:.6f}, "
            f"position={np.round(base[vertex_id], 5)}"
        )

print("\n========== SAVED EXPRESSION CONTRIBUTION ==========")
saved_deformation = np.einsum("i,ivc->vc", expr, basis)
print("Total deformation norm:", np.linalg.norm(saved_deformation))
print("Maximum vertex displacement:", np.linalg.norm(saved_deformation, axis=1).max())
print("Vertices displaced > 0.001:", (np.linalg.norm(saved_deformation, axis=1) > 0.001).sum())

print("\nAnalysis complete. No project assets modified.")

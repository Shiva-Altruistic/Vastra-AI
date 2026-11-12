import json
import numpy as np
import torch
import trimesh
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output"
ALIGN = OUT / "person4_alignment"
ALIGN.mkdir(parents=True, exist_ok=True)

CHECKPOINT = ROOT / "mica/data/pretrained/mica.tar"

# --------------------------------------------------
# Load fresh MICA geometry and existing MHR landmarks
# --------------------------------------------------

head = np.load(OUT / "vastra_mica_vertices.npy")
mhr = np.load(ALIGN / "person4_238_facial_keypoints.npy")

mesh = trimesh.load(
    OUT / "vastra_mica_head.obj",
    force="mesh",
    process=False
)

faces = np.asarray(mesh.faces, dtype=np.int64)

if head.shape != (5023, 3):
    raise ValueError(f"Unexpected MICA vertices: {head.shape}")

if not np.array_equal(mesh.vertices, head):
    if not np.allclose(mesh.vertices, head, atol=1e-7):
        raise ValueError("OBJ vertices do not match fresh MICA vertices")

# --------------------------------------------------
# Generate fresh FLAME 68 landmarks from checkpoint
# --------------------------------------------------

print("[1/4] Loading FLAME landmark definitions...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

state = checkpoint["flameModel"]

flame_faces = state["generator.faces_tensor"].cpu().numpy()
landmark_faces = state["generator.full_lmk_faces_idx"][0].cpu().numpy()
landmark_bary = state["generator.full_lmk_bary_coords"][0].cpu().numpy()

if len(landmark_faces) != 68:
    raise ValueError(f"Expected 68 landmarks, got {len(landmark_faces)}")

if not np.array_equal(faces, flame_faces):
    raise ValueError("OBJ topology differs from checkpoint FLAME topology")

triangles = head[faces[landmark_faces]]

fresh_landmarks = np.sum(
    triangles * landmark_bary[:, :, None],
    axis=1
)

landmark_path = ALIGN / "mica_flame_68_landmarks_fresh.npy"
np.save(landmark_path, fresh_landmarks)

print("Fresh landmarks:", fresh_landmarks.shape)
print("Saved:", landmark_path)

# --------------------------------------------------
# Weighted Umeyama alignment
# --------------------------------------------------

print("\n[2/4] Aligning fresh MICA landmarks to Person4...")

def P(index):
    return mhr[index - 70]

pairs = [
    ("chin", 8, P(77)),
    ("nose_root", 27, P(71)),
    ("nose_tip", 30, P(178)),
    ("nose_base", 33, P(179)),
    ("right_eye_outer", 36, (P(121) + P(162)) / 2),
    ("right_eye_inner", 39, (P(120) + P(161)) / 2),
    ("left_eye_inner", 42, (P(96) + P(144)) / 2),
    ("left_eye_outer", 45, (P(97) + P(145)) / 2),
    ("right_mouth_corner", 48, P(188)),
    ("left_mouth_corner", 54, P(189)),
]

source = np.array([fresh_landmarks[i] for _, i, _ in pairs])
target = np.array([p for _, _, p in pairs])

weights = np.array([
    1.0, 2.0, 3.0, 2.0,
    1.5, 1.5, 1.5, 1.5,
    1.5, 1.5
], dtype=np.float64)

weights /= weights.sum()

source_center = np.sum(source * weights[:, None], axis=0)
target_center = np.sum(target * weights[:, None], axis=0)

X = source - source_center
Y = target - target_center

cov = (Y * weights[:, None]).T @ X

U, singular, Vt = np.linalg.svd(cov)

D = np.eye(3)
D[2, 2] = np.linalg.det(U @ Vt)

R = U @ D @ Vt

variance = np.sum(weights * np.sum(X * X, axis=1))

scale = np.sum(singular * np.diag(D)) / variance

translation = target_center - scale * (R @ source_center)

def transform(points):
    return scale * (points @ R.T) + translation

aligned_head = transform(head)
aligned_landmarks = transform(fresh_landmarks)

residuals = np.linalg.norm(
    transform(source) - target,
    axis=1
)

# --------------------------------------------------
# Export separate aligned geometry
# --------------------------------------------------

print("\n[3/4] Exporting aligned head...")

aligned_obj = ALIGN / "mica_head_person4_fresh_aligned.obj"

with open(aligned_obj, "w") as f:
    f.write("# Fresh MICA head aligned to Person4\n")

    for v in aligned_head:
        f.write("v %.9f %.9f %.9f\n" % tuple(v))

    for tri in faces:
        a, b, c = tri + 1
        f.write(f"f {a} {b} {c}\n")

np.save(
    ALIGN / "mica_head_person4_fresh_aligned_vertices.npy",
    aligned_head
)

np.save(
    ALIGN / "mica_landmarks_person4_fresh_aligned.npy",
    aligned_landmarks
)

# --------------------------------------------------
# Save alignment report
# --------------------------------------------------

report = {
    "source": "Fresh MICA reconstruction",
    "target": "Person4 Sapiens/MHR landmarks",
    "method": "Weighted Umeyama similarity alignment",
    "landmarks": 68,
    "scale": float(scale),
    "rotation_determinant": float(np.linalg.det(R)),
    "rotation_matrix": R.tolist(),
    "translation": translation.tolist(),
    "residual_mean_mm": float(residuals.mean() * 1000),
    "residual_median_mm": float(np.median(residuals) * 1000),
    "residual_max_mm": float(residuals.max() * 1000),
    "anchors": [
        {
            "name": name,
            "mica_index": int(index),
            "residual_mm": float(residuals[i] * 1000)
        }
        for i, (name, index, _) in enumerate(pairs)
    ],
    "output": str(aligned_obj)
}

report_path = ALIGN / "fresh_mica_person4_alignment_report.json"

with open(report_path, "w") as f:
    json.dump(report, f, indent=2)

# --------------------------------------------------
# Results
# --------------------------------------------------

print("\n[4/4] Alignment completed")

print("Scale:", scale)
print("Rotation determinant:", np.linalg.det(R))
print("Translation:", translation)

print("\nAnchor residuals:")
for (name, index, _), error in zip(pairs, residuals):
    print(f"{name:22s} FLAME {index:2d}: {error * 1000:.2f} mm")

print("\nMean residual:", residuals.mean() * 1000, "mm")
print("Median residual:", np.median(residuals) * 1000, "mm")
print("Maximum residual:", residuals.max() * 1000, "mm")

print("\nAligned OBJ:", aligned_obj)
print("Report:", report_path)
print("\nOriginal MICA and MHR assets were not modified.")

import json
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output"
ALIGN = OUT / "person4_alignment"
ALIGN.mkdir(parents=True, exist_ok=True)

mica = np.load(ALIGN / "mica_flame_68_landmarks.npy")
mhr = np.load(ALIGN / "person4_238_facial_keypoints.npy")
head = np.load(OUT / "vastra_mica_vertices.npy")

# MHR coordinates are indexed by Sapiens global index.
def P(index):
    return mhr[index - 70]

# MICA FLAME landmark index -> MHR target coordinate.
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

source = np.array([mica[i] for _, i, _ in pairs])
target = np.array([p for _, _, p in pairs])

# Weights prioritize stable central facial features.
weights = np.array([
    1.0, 2.0, 3.0, 2.0,
    1.5, 1.5, 1.5, 1.5,
    1.5, 1.5
], dtype=np.float64)
weights /= weights.sum()

# Weighted Umeyama similarity alignment.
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

aligned_landmarks = transform(source)
residuals = np.linalg.norm(aligned_landmarks - target, axis=1)
aligned_head = transform(head)

# Save a separate aligned head; original MICA and Person 4 files remain untouched.
np.save(ALIGN / "mica_head_person4_aligned_vertices.npy", aligned_head)
np.save(ALIGN / "mica_landmarks_person4_aligned.npy", aligned_landmarks)

def write_obj(path, vertices, faces):
    with open(path, "w") as f:
        f.write("# MICA head aligned to Person 4; separate preview asset\n")
        for v in vertices:
            f.write("v %.9f %.9f %.9f\n" % tuple(v))
        for tri in faces:
            a, b, c = tri + 1
            f.write(f"f {a} {b} {c}\n")

# Preserve original MICA topology.
import trimesh
mesh = trimesh.load(OUT / "vastra_mica_head.obj", process=False)
write_obj(
    ALIGN / "mica_head_person4_aligned.obj",
    aligned_head,
    np.asarray(mesh.faces)
)

report = {
    "method": "weighted Umeyama similarity alignment",
    "source": "MICA FLAME 68 landmarks",
    "target": "Person 4 Sapiens/MHR landmarks",
    "scale": float(scale),
    "rotation_matrix": R.tolist(),
    "translation": translation.tolist(),
    "anchors": [
        {
            "name": name,
            "mica_index": int(index),
            "target": target[i].tolist(),
            "residual_m": float(residuals[i])
        }
        for i, (name, index, _) in enumerate(pairs)
    ],
    "residual_mean_m": float(residuals.mean()),
    "residual_median_m": float(np.median(residuals)),
    "residual_max_m": float(residuals.max()),
    "note": "Initial rigid-scale fit. Inspect before any mesh replacement."
}

with open(ALIGN / "mica_person4_alignment_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nAlignment results")
print("Scale:", scale)
print("Rotation determinant:", np.linalg.det(R))
print("Translation:", translation)
print("\nAnchor residuals:")
for (name, index, _), error in zip(pairs, residuals):
    print(f"{name:22s} FLAME {index:2d}: {error * 1000:.2f} mm")

print("\nMean residual:", residuals.mean() * 1000, "mm")
print("Median residual:", np.median(residuals) * 1000, "mm")
print("Maximum residual:", residuals.max() * 1000, "mm")

print("\nSaved aligned head:")
print(ALIGN / "mica_head_person4_aligned.obj")
print("Original avatar and MICA files were not modified.")

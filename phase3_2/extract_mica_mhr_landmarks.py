from pathlib import Path
import csv
import numpy as np
import torch

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"
OUT.mkdir(parents=True, exist_ok=True)

MICA_CKPT = ROOT / "mica/data/pretrained/mica.tar"
MICA_VERTICES = np.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_vertices.npy"
).astype(np.float64)

print("Loading MICA checkpoint...")
ckpt = torch.load(
    MICA_CKPT, map_location="cpu", weights_only=False
)
gen = ckpt["flameModel"]

faces = gen["generator.faces_tensor"].cpu().numpy().astype(np.int64)
face_idx = gen["generator.full_lmk_faces_idx"].cpu().numpy().reshape(-1)
bary = gen["generator.full_lmk_bary_coords"].cpu().numpy().reshape(-1, 3)

if len(face_idx) != 68:
    raise RuntimeError(f"Expected 68 FLAME landmarks, got {len(face_idx)}")

triangles = faces[face_idx]
mica_landmarks = (
    MICA_VERTICES[triangles] * bary[:, :, None]
).sum(axis=1)

np.save(OUT / "mica_flame_68_landmarks.npy", mica_landmarks)

with (OUT / "mica_flame_68_landmarks.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["flame_landmark_index", "x", "y", "z"])
    for i, p in enumerate(mica_landmarks):
        w.writerow([i, *p.tolist()])

print("\nMICA FLAME 68 landmarks")
print("Bounds:", mica_landmarks.min(axis=0), mica_landmarks.max(axis=0))
print("Center:", mica_landmarks.mean(axis=0))
for i, p in enumerate(mica_landmarks):
    print(f"{i:02d}: {p}")

print("\nLoading Person 4 MHR landmarks...")
mhr = np.load(OUT / "person4_238_facial_keypoints.npy")

with (OUT / "mhr_238_landmarks.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mhr_landmark_index", "checkpoint_row", "x", "y", "z"])
    for i, p in enumerate(mhr):
        w.writerow([i, i + 70, *p.tolist()])

print("\nMHR facial landmark sample")
for i in list(range(20)) + list(range(218, 238)):
    print(f"{i:03d} (row {i+70}): {mhr[i]}")

print("\nMHR keypoint-related checkpoint entries:")
mhr_ckpt = torch.load(
    ROOT / "checkpoints/sam-3d-body-dinov3/model.ckpt",
    map_location="cpu",
    mmap=True,
    weights_only=False
)
state = mhr_ckpt.get("state_dict", mhr_ckpt)

for key in sorted(state):
    if any(term in key.lower() for term in (
        "keypoint", "landmark", "face", "head_pose"
    )):
        value = state[key]
        if hasattr(value, "shape"):
            print(key, tuple(value.shape))
        else:
            print(key, type(value).__name__)

print("\nSaved landmark files to:", OUT)

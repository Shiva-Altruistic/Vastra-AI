from pathlib import Path
import csv
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path.cwd()

JOB = ROOT / "reconstruction-api/outputs/jobs/4ffa5903-e01d-48c1-968e-c13823d67cf4/sam_output/person_person_4.npz"
MODEL = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
CHECKPOINT = ROOT / "checkpoints/sam-3d-body-dinov3/model.ckpt"
MICA = ROOT / "vastra-evaluation/mica-output/vastra_mica_vertices.npy"

OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"
OUT.mkdir(parents=True, exist_ok=True)

print("Loading Person 4...")
with np.load(JOB) as d:
    vertices = d["original_vertices"].astype(np.float64)
    faces = d["faces"].astype(np.int64)

print("Loading MHR keypoint mapping...")
checkpoint = torch.load(
    CHECKPOINT, map_location="cpu", mmap=True, weights_only=False
)
state = checkpoint.get("state_dict", checkpoint)
mapping = state["head_pose.keypoint_mapping"].float().numpy()

if mapping.shape != (308, 18566):
    raise RuntimeError(f"Unexpected mapping shape: {mapping.shape}")

if vertices.shape != (18439, 3):
    raise RuntimeError(f"Unexpected Person 4 mesh: {vertices.shape}")

if faces.shape != (36874, 3):
    raise RuntimeError(f"Unexpected Person 4 topology: {faces.shape}")

facial_mapping = mapping[70:308, :18439]
joint_weights = mapping[70:308, 18439:]

if np.abs(joint_weights).max() > 1e-7:
    raise RuntimeError("Unexpected joint weights in facial mapping")

if not np.allclose(facial_mapping.sum(axis=1), 1, atol=1e-4):
    raise RuntimeError("Facial mapping weights are invalid")

# Apply the MHR facial mapping to Person 4's native posed mesh.
facial_points = facial_mapping @ vertices

print("Loading MICA face...")
mica_vertices = np.load(MICA).astype(np.float64)

if mica_vertices.shape != (5023, 3):
    raise RuntimeError(f"Unexpected MICA mesh: {mica_vertices.shape}")

# Reuse the existing MHR facial candidate indices.
mask_path = ROOT / "phase3_2/diagnostics/full_face_candidate/full_face_vertex_mask.npy"
mask = np.load(mask_path)

if mask.shape != (18439,):
    raise RuntimeError(f"Unexpected face mask shape: {mask.shape}")

mhr_face = vertices[mask]

# Save the current Person 4 facial landmarks and region.
np.save(OUT / "person4_238_facial_keypoints.npy", facial_points)
np.save(OUT / "person4_face_region_vertices.npy", mhr_face)

with (OUT / "person4_238_facial_keypoints.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["checkpoint_row", "x", "y", "z"])
    for i, p in enumerate(facial_points):
        writer.writerow([i + 70, *p.tolist()])

# Save a geometric summary for registration planning.
def report(name, points):
    print(f"\n{name}")
    print("Count:", len(points))
    print("Min:", points.min(axis=0))
    print("Max:", points.max(axis=0))
    print("Center:", points.mean(axis=0))

report("Person 4 facial landmarks", facial_points)
report("Person 4 face surface", mhr_face)
report("MICA head", mica_vertices)

# Nearest-surface distances are diagnostic only, not correspondences.
tree = cKDTree(mhr_face)
distances, _ = tree.query(facial_points, k=1)

print("\nFacial landmark to face-surface distances:")
print("Minimum:", float(distances.min()))
print("Median:", float(np.median(distances)))
print("Maximum:", float(distances.max()))

print("\nSaved alignment data to:", OUT)
print("No original avatar, mesh, rig, or skin weights modified.")

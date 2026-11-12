from pathlib import Path
import csv
import numpy as np
import torch
import trimesh

ROOT = Path.cwd()
CHECKPOINT = ROOT / "checkpoints/sam-3d-body-dinov3/model.ckpt"
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT_DIR = ROOT / "phase3_2/diagnostics/facial_keypoints_308"

OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading checkpoint...")
checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    mmap=True,
    weights_only=False
)

state = checkpoint.get("state_dict", checkpoint)
key = "head_pose.keypoint_mapping"

if key not in state:
    candidates = [k for k in state if k.endswith("keypoint_mapping")]
    raise KeyError(f"Could not find {key}. Candidates: {candidates}")

mapping = state[key].detach().cpu().float().numpy()

print("Loading MHR model...")
model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
buffers = dict(model.named_buffers())

rest_vertices = buffers[
    "character_torch.mesh.rest_vertices"
].detach().cpu().float().numpy()

faces = buffers[
    "character_torch.mesh.faces"
].detach().cpu().long().numpy()

print(f"Mapping shape: {mapping.shape}")
print(f"Rest vertices: {rest_vertices.shape}")
print(f"Mesh faces: {faces.shape}")

if mapping.shape != (308, 18566):
    raise ValueError(f"Unexpected keypoint mapping shape: {mapping.shape}")

if rest_vertices.shape != (18439, 3):
    raise ValueError(f"Unexpected rest mesh shape: {rest_vertices.shape}")

# Rows 70–307 are the facial-keypoint candidates.
# Their mapping should use mesh vertices only, not skeleton joints.
facial_mapping = mapping[70:308, :18439]
joint_weights = mapping[70:308, 18439:]

joint_weight_max = float(np.abs(joint_weights).max())
weight_sums = facial_mapping.sum(axis=1)

print(f"Maximum facial joint weight: {joint_weight_max:.8f}")
print(f"Facial vertex-weight sum range: "
      f"{weight_sums.min():.6f} to {weight_sums.max():.6f}")

if joint_weight_max > 1e-7:
    raise ValueError(
        "Unexpected joint weights found in facial rows. "
        "Stopping rather than generating potentially incorrect coordinates."
    )

if not np.allclose(weight_sums, 1.0, atol=1e-4):
    raise ValueError("Some facial keypoint weights do not sum to 1.")

# Weighted average of native MHR mesh vertices.
facial_points = facial_mapping @ rest_vertices

# Save coordinates and weight statistics.
csv_path = OUT_DIR / "facial_keypoints_70_307.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "checkpoint_row",
        "facial_keypoint_index",
        "x",
        "y",
        "z",
        "vertex_weight_sum",
        "nonzero_vertex_weights"
    ])

    for i, point in enumerate(facial_points):
        row = i + 70
        writer.writerow([
            row,
            i,
            *[float(v) for v in point],
            float(weight_sums[i]),
            int(np.count_nonzero(facial_mapping[i]))
        ])

# Build a diagnostic scene. The original native mesh is not modified.
mesh = trimesh.Trimesh(
    vertices=rest_vertices.copy(),
    faces=faces.copy(),
    process=False
)
mesh.visual.face_colors = [180, 180, 190, 255]

scene = trimesh.Scene()
scene.add_geometry(mesh, node_name="MHR_Native_Head_Body_Mesh")

# Add one small sphere per facial keypoint.
# The sphere radius is only for visualization; it does not represent anatomy.
marker_radius = 0.22

for i, point in enumerate(facial_points):
    marker = trimesh.creation.icosphere(
        subdivisions=1,
        radius=marker_radius
    )
    marker.apply_translation(point)

    # Color groups are only visual grouping, not confirmed semantic labels.
    if i < 50:
        color = [255, 65, 65, 255]
    elif i < 110:
        color = [255, 190, 40, 255]
    elif i < 170:
        color = [50, 190, 255, 255]
    elif i < 220:
        color = [70, 220, 130, 255]
    else:
        color = [190, 100, 255, 255]

    marker.visual.face_colors = color
    scene.add_geometry(
        marker,
        node_name=f"keypoint_row_{i + 70:03d}"
    )

glb_path = OUT_DIR / "mhr_308_facial_keypoints_overlay.glb"
scene.export(glb_path)

# Also export the points separately for inspection.
point_cloud = trimesh.points.PointCloud(
    facial_points,
    colors=np.tile([255, 60, 60, 255], (len(facial_points), 1))
)
points_path = OUT_DIR / "facial_keypoints_only.ply"
point_cloud.export(points_path)

print("\nDIAGNOSTIC EXPORT COMPLETE")
print(f"Facial keypoints: {len(facial_points)}")
print(f"GLB overlay: {glb_path}")
print(f"CSV coordinates: {csv_path}")
print(f"Point cloud: {points_path}")
print("\nCoordinate bounds:")
print("X:", facial_points[:, 0].min(), "to", facial_points[:, 0].max())
print("Y:", facial_points[:, 1].min(), "to", facial_points[:, 1].max())
print("Z:", facial_points[:, 2].min(), "to", facial_points[:, 2].max())

print("\nFirst 10 keypoints:")
for i, point in enumerate(facial_points[:10], start=70):
    print(f"Row {i}: {point}")

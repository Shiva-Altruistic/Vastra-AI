from pathlib import Path
import csv
import json
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, connected_components

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
CHECKPOINT = ROOT / "checkpoints/sam-3d-body-dinov3/model.ckpt"
OUT = ROOT / "phase3_2/diagnostics/full_face_candidate"
OUT.mkdir(parents=True, exist_ok=True)

# Candidate selection thresholds in native MHR coordinates.
FRONT_Z_MIN = 7.0
FACE_Y_MIN = 150.0
FACE_Y_MAX = 166.0
FACE_ABS_X_MAX = 7.5
GEODESIC_RADIUS = 2.5

print("Loading MHR checkpoint and native mesh...")
checkpoint = torch.load(
    CHECKPOINT, map_location="cpu", mmap=True, weights_only=False
)
state = checkpoint.get("state_dict", checkpoint)
mapping = state["head_pose.keypoint_mapping"].detach().cpu().float().numpy()

model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
buffers = dict(model.named_buffers())
vertices = buffers["character_torch.mesh.rest_vertices"].detach().cpu().numpy()
faces = buffers["character_torch.mesh.faces"].detach().cpu().numpy().astype(np.int64)

if mapping.shape != (308, 18566):
    raise ValueError(f"Unexpected mapping shape: {mapping.shape}")

# Facial rows 70–307 contain mesh-vertex weights only.
facial_mapping = mapping[70:308, :18439]
joint_weights = mapping[70:308, 18439:]

if np.abs(joint_weights).max() > 1e-7:
    raise ValueError("Facial rows unexpectedly contain joint weights.")

if not np.allclose(facial_mapping.sum(axis=1), 1.0, atol=1e-4):
    raise ValueError("Facial keypoint weights do not sum to one.")

keypoints = facial_mapping @ vertices

# Select candidate front-face landmarks using native 3D coordinates.
selected = (
    (keypoints[:, 2] >= FRONT_Z_MIN)
    & (keypoints[:, 1] >= FACE_Y_MIN)
    & (keypoints[:, 1] <= FACE_Y_MAX)
    & (np.abs(keypoints[:, 0]) <= FACE_ABS_X_MAX)
)

selected_rows = np.flatnonzero(selected) + 70
selected_points = keypoints[selected]

if len(selected_points) < 20:
    raise RuntimeError(
        f"Only {len(selected_points)} landmarks selected. "
        "Review the coordinate thresholds before proceeding."
    )

print(f"All facial landmarks: {len(keypoints)}")
print(f"Candidate front-face landmarks: {len(selected_points)}")
print(f"Selected checkpoint rows: {selected_rows.tolist()}")

# Find nearest mesh vertices to the selected keypoint positions.
tree = cKDTree(vertices)
nearest_distances, nearest_vertices = tree.query(selected_points, k=1)

print(
    "Nearest mesh-vertex distance range: "
    f"{nearest_distances.min():.4f} to {nearest_distances.max():.4f}"
)

# Build weighted mesh adjacency graph.
print("Building mesh graph...")
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
])
edges = np.unique(np.sort(edges, axis=1), axis=0)

lengths = np.linalg.norm(
    vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1
)

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
weights = np.concatenate([lengths, lengths])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(len(vertices), len(vertices))
).tocsr()

# Expand from all selected facial landmarks over the surface.
print("Calculating face-surface geodesic region...")
distances = dijkstra(
    graph,
    directed=False,
    indices=np.unique(nearest_vertices)
)
minimum_distance = distances.min(axis=0)

vertex_mask = minimum_distance <= GEODESIC_RADIUS
triangle_mask = vertex_mask[faces].all(axis=1)

vertex_indices = np.flatnonzero(vertex_mask)
triangle_indices = np.flatnonzero(triangle_mask)

if len(vertex_indices) == 0 or len(triangle_indices) == 0:
    raise RuntimeError("Candidate face mask is empty.")

subgraph = graph[vertex_indices][:, vertex_indices]
component_count, _ = connected_components(subgraph, directed=False)

# Export isolated candidate face mesh.
candidate_vertices = vertices[vertex_indices]
candidate_faces = np.searchsorted(vertex_indices, faces[triangle_mask])

face_mesh = trimesh.Trimesh(
    vertices=candidate_vertices.copy(),
    faces=candidate_faces.copy(),
    process=False
)
face_mesh.visual.face_colors = [255, 135, 100, 255]
face_mesh.export(OUT / "full_face_candidate.glb")

# Export complete mesh with candidate region highlighted.
full_mesh = trimesh.Trimesh(
    vertices=vertices.copy(),
    faces=faces.copy(),
    process=False
)
colors = np.tile(
    np.array([175, 175, 185, 255], dtype=np.uint8),
    (len(faces), 1)
)
colors[triangle_mask] = [255, 105, 75, 255]
full_mesh.visual.face_colors = colors
full_mesh.export(OUT / "full_face_candidate_highlighted.glb")

# Export all 238 landmarks and selection status.
with (OUT / "all_238_facial_keypoints.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "checkpoint_row", "x", "y", "z",
        "selected_front_face", "nearest_vertex_index",
        "nearest_vertex_distance"
    ])

    all_nearest_distances, all_nearest_vertices = tree.query(keypoints, k=1)

    for i, point in enumerate(keypoints):
        writer.writerow([
            i + 70,
            *point.tolist(),
            bool(selected[i]),
            int(all_nearest_vertices[i]),
            float(all_nearest_distances[i])
        ])

np.save(OUT / "full_face_vertex_mask.npy", vertex_mask)
np.save(OUT / "full_face_triangle_mask.npy", triangle_mask)
np.save(OUT / "full_face_geodesic_distances.npy", minimum_distance)

report = {
    "coordinate_system": "Native MHR rest mesh",
    "total_facial_keypoints": int(len(keypoints)),
    "selected_front_face_keypoints": int(len(selected_points)),
    "selected_checkpoint_rows": selected_rows.tolist(),
    "selection_thresholds": {
        "z_min": FRONT_Z_MIN,
        "y_min": FACE_Y_MIN,
        "y_max": FACE_Y_MAX,
        "absolute_x_max": FACE_ABS_X_MAX,
        "geodesic_radius": GEODESIC_RADIUS
    },
    "nearest_mesh_vertex_distance_min": float(nearest_distances.min()),
    "nearest_mesh_vertex_distance_max": float(nearest_distances.max()),
    "total_mesh_vertices": int(len(vertices)),
    "total_mesh_triangles": int(len(faces)),
    "candidate_face_vertices": int(len(vertex_indices)),
    "candidate_face_triangles": int(len(triangle_indices)),
    "connected_components": int(component_count),
    "candidate_bounds_min": candidate_vertices.min(axis=0).tolist(),
    "candidate_bounds_max": candidate_vertices.max(axis=0).tolist(),
    "production_avatar_modified": False,
    "rig_modified": False,
    "skin_weights_modified": False,
    "status": "Diagnostic candidate; visual boundary validation required."
}

with (OUT / "full_face_candidate_report.json").open("w") as f:
    json.dump(report, f, indent=2)

print("\nCANDIDATE EXPORT COMPLETE")
print(json.dumps(report, indent=2))
print(f"\nOutput directory: {OUT}")

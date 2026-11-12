import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

# Load original MHR geometry.
data = np.load(ROOT / "vastra-evaluation/vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]
joints = data["pred_joint_coords"]

mhr = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

# Load MICA boundary projection results.
projection_report = json.loads(
    (OUT / "mica_to_mhr_surface_distance_report.json").read_text()
)
records = projection_report["per_point"]

mica_ids = np.array([
    item["mica_vertex_id"] for item in records
])
projected = np.array([
    item["nearest_mhr_point"] for item in records
])
triangle_ids = np.array([
    item["nearest_mhr_triangle"] for item in records
])
mica_distances = np.array([
    item["surface_distance_mm"] for item in records
])

# Load MICA geometry and source boundary.
mica_vertices = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_faces = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
).faces
source = mica_vertices[mica_ids]

# Load existing facial landmarks.
facial_landmarks = np.load(
    OUT / "person4_238_facial_keypoints.npy"
)

# Build MHR face adjacency graph.
face_adjacency = mhr.face_adjacency
face_count = len(faces)

rows = np.concatenate([
    face_adjacency[:, 0],
    face_adjacency[:, 1]
])
cols = np.concatenate([
    face_adjacency[:, 1],
    face_adjacency[:, 0]
])

graph = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(face_count, face_count)
).tocsr()

component_count, component_labels = connected_components(
    graph,
    directed=False
)

face_centers = mhr.triangles_center
face_normals = mhr.face_normals

# Nearest reference landmarks and joints.
joint_tree = cKDTree(joints)
facial_tree = cKDTree(facial_landmarks)

joint_distances, joint_indices = joint_tree.query(projected)
facial_distances, facial_indices = facial_tree.query(projected)

# Check direct adjacency between consecutive projected triangles.
adjacency_pairs = []
for i in range(len(triangle_ids)):
    j = (i + 1) % len(triangle_ids)
    a = int(triangle_ids[i])
    b = int(triangle_ids[j])

    adjacent = (
        a == b or
        graph[a, b] > 0
    )

    adjacency_pairs.append({
        "point_a": i,
        "point_b": j,
        "triangle_a": a,
        "triangle_b": b,
        "same_triangle_or_adjacent": bool(adjacent),
        "center_distance_mm": float(
            np.linalg.norm(face_centers[a] - face_centers[b]) * 1000
        ),
        "same_connected_component": bool(
            component_labels[a] == component_labels[b]
        )
    })

# Unique projected triangle statistics.
unique_triangles, triangle_counts = np.unique(
    triangle_ids,
    return_counts=True
)

selected_components = component_labels[triangle_ids]

# Projection vector and normal relationship.
projection_vectors = source - projected
projection_lengths = np.linalg.norm(
    projection_vectors, axis=1
)
unit_vectors = projection_vectors / np.maximum(
    projection_lengths[:, None], 1e-12
)

selected_normals = face_normals[triangle_ids]
normal_dot = np.sum(selected_normals * unit_vectors, axis=1)

# Create per-point report.
per_point = []

for i in range(len(projected)):
    tid = int(triangle_ids[i])
    per_point.append({
        "boundary_point": i,
        "mica_vertex_id": int(mica_ids[i]),
        "mhr_triangle_id": tid,
        "mhr_triangle_vertices": faces[tid].tolist(),
        "mhr_triangle_center": face_centers[tid].tolist(),
        "mhr_triangle_normal": face_normals[tid].tolist(),
        "projected_point": projected[i].tolist(),
        "projection_distance_mm": float(mica_distances[i]),
        "nearest_joint_id": int(joint_indices[i]),
        "nearest_joint_distance_mm": float(joint_distances[i] * 1000),
        "nearest_facial_landmark_id": int(facial_indices[i]),
        "nearest_facial_landmark_distance_mm": float(facial_distances[i] * 1000),
        "normal_alignment": float(normal_dot[i]),
        "face_component": int(component_labels[tid])
    })

adjacent_count = sum(
    item["same_triangle_or_adjacent"] for item in adjacency_pairs
)

report = {
    "MHR_face_count": int(face_count),
    "MHR_connected_component_count": int(component_count),
    "unique_projected_triangle_count": int(len(unique_triangles)),
    "projected_triangle_ids": unique_triangles.tolist(),
    "projected_triangle_occurrences": triangle_counts.tolist(),
    "projected_face_component_ids": selected_components.tolist(),
    "consecutive_triangle_adjacency_count": int(adjacent_count),
    "consecutive_triangle_pair_count": int(len(adjacency_pairs)),
    "consecutive_triangle_adjacency_ratio": float(
        adjacent_count / len(adjacency_pairs)
    ),
    "projection_distance_mean_mm": float(mica_distances.mean()),
    "projection_distance_p95_mm": float(np.percentile(mica_distances, 95)),
    "nearest_joint_distance_mean_mm": float(joint_distances.mean() * 1000),
    "nearest_facial_landmark_distance_mean_mm": float(
        facial_distances.mean() * 1000
    ),
    "normal_alignment_mean": float(normal_dot.mean()),
    "normal_alignment_min": float(normal_dot.min()),
    "normal_alignment_max": float(normal_dot.max()),
    "consecutive_pairs": adjacency_pairs,
    "per_point": per_point
}

report_path = OUT / "triangle_continuity_report.json"
report_path.write_text(json.dumps(report, indent=2))

# Diagnostic visualization.
scene = trimesh.Scene()

body = mhr.copy()
body.visual.face_colors = [165, 165, 175, 115]
scene.add_geometry(body, node_name="Original_MHR")

head = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=mica_faces,
    process=False
)
head.visual.face_colors = [215, 215, 225, 190]
scene.add_geometry(head, node_name="Aligned_MICA")

# Highlight all unique triangles selected by projection.
highlight = trimesh.Trimesh(
    vertices=vertices,
    faces=faces[unique_triangles],
    process=False
)
highlight.visual.face_colors = [255, 90, 45, 255]
scene.add_geometry(highlight, node_name="Projected_MHR_Triangles")

# Mark the projected point sequence.
projected_path = trimesh.load_path(
    np.stack([projected, np.roll(projected, -1, axis=0)], axis=1)
)
projected_path.colors = np.tile(
    [255, 40, 40, 255],
    (len(projected_path.entities), 1)
)
scene.add_geometry(projected_path, node_name="Projected_Point_Sequence")

source_path = trimesh.load_path(
    np.stack([source, np.roll(source, -1, axis=0)], axis=1)
)
source_path.colors = np.tile(
    [30, 230, 90, 255],
    (len(source_path.entities), 1)
)
scene.add_geometry(source_path, node_name="MICA_Source_Boundary")

# Show nearest-point connectors.
connectors = trimesh.load_path(
    np.stack([source, projected], axis=1)
)
connectors.colors = np.tile(
    [255, 200, 20, 255],
    (len(connectors.entities), 1)
)
scene.add_geometry(connectors, node_name="Projection_Connectors")

glb_path = OUT / "triangle_continuity_diagnostic.glb"
scene.export(glb_path)

print("\n--- TRIANGLE CONTINUITY RESULTS ---")
print("MHR faces:", face_count)
print("MHR connected components:", component_count)
print("Unique projected triangles:", len(unique_triangles))
print(
    "Consecutive triangle pairs directly adjacent:",
    adjacent_count, "/", len(adjacency_pairs)
)
print(
    "Adjacency ratio:",
    round(adjacent_count / len(adjacency_pairs), 3)
)
print(
    "Projected face component IDs:",
    np.unique(selected_components)
)
print(
    "Mean nearest joint distance (mm):",
    round(joint_distances.mean() * 1000, 2)
)
print(
    "Mean nearest facial landmark distance (mm):",
    round(facial_distances.mean() * 1000, 2)
)
print("Mean normal alignment:", round(normal_dot.mean(), 4))

print("\nPer-point triangle mapping:")
for item in per_point:
    print(
        f"Point {item['boundary_point']:02d} | "
        f"Face {item['mhr_triangle_id']:5d} | "
        f"Joint {item['nearest_joint_id']:3d} "
        f"({item['nearest_joint_distance_mm']:6.1f} mm) | "
        f"Facial landmark {item['nearest_facial_landmark_id']:3d} "
        f"({item['nearest_facial_landmark_distance_mm']:6.1f} mm)"
    )

print("\nConsecutive adjacency:")
for item in adjacency_pairs:
    print(
        f"{item['point_a']:02d}->{item['point_b']:02d}: "
        f"adjacent={item['same_triangle_or_adjacent']} | "
        f"face-center distance={item['center_distance_mm']:.1f} mm"
    )

print("\nGLB:", glb_path)
print("Report:", report_path)

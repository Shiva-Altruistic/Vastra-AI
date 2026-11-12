from pathlib import Path
import csv
import json
import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT = ROOT / "phase3_2/diagnostics/face_only_mask"
OUT.mkdir(parents=True, exist_ok=True)

# Verified facial anchors in the native MHR mesh.
ANCHORS = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
}

# This radius reproduces the previously inspected provisional r4 patch.
GEODESIC_RADIUS = 4.0

print("Loading native MHR model...")
model = torch.jit.load(str(MODEL_PATH), map_location="cpu")
buffers = dict(model.named_buffers())

vertices = buffers[
    "character_torch.mesh.rest_vertices"
].detach().cpu().numpy().astype(np.float64)

faces = buffers[
    "character_torch.mesh.faces"
].detach().cpu().numpy().astype(np.int64)

print(f"Mesh vertices: {len(vertices)}")
print(f"Mesh faces: {len(faces)}")

# Build an undirected weighted mesh graph.
print("Building mesh connectivity...")
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
])
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

edge_lengths = np.linalg.norm(
    vertices[edges[:, 0]] - vertices[edges[:, 1]],
    axis=1
)

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
weights = np.concatenate([edge_lengths, edge_lengths])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(len(vertices), len(vertices))
).tocsr()

# Calculate geodesic distance from the nose and both eye anchors.
anchor_indices = list(ANCHORS.values())

print("Calculating geodesic distances...")
distances = dijkstra(
    graph,
    directed=False,
    indices=anchor_indices
)

minimum_distance = distances.min(axis=0)
vertex_mask = minimum_distance <= GEODESIC_RADIUS

# Keep only triangles whose three vertices are inside the face region.
face_mask = vertex_mask[faces].all(axis=1)

face_vertex_indices = np.flatnonzero(vertex_mask)
face_face_indices = np.flatnonzero(face_mask)

face_vertices = vertices[face_vertex_indices]
face_faces = np.searchsorted(
    face_vertex_indices,
    faces[face_mask]
)

print("\nFace-region validation:")
print(f"Selected vertices: {len(face_vertex_indices)}")
print(f"Selected triangles: {len(face_face_indices)}")
print(f"Excluded vertices: {len(vertices) - len(face_vertex_indices)}")
print(f"Excluded triangles: {len(faces) - len(face_face_indices)}")

if len(face_vertex_indices) == 0 or len(face_face_indices) == 0:
    raise RuntimeError("Face mask is empty.")

# Verify that the selected face region is connected.
subgraph = graph[face_vertex_indices][:, face_vertex_indices]
from scipy.sparse.csgraph import connected_components
component_count, component_labels = connected_components(
    subgraph, directed=False
)
print(f"Connected components: {component_count}")

# Save full-mesh masks. These are diagnostic outputs only.
np.save(OUT / "face_vertex_mask.npy", vertex_mask)
np.save(OUT / "face_triangle_mask.npy", face_mask)
np.save(OUT / "face_vertex_indices.npy", face_vertex_indices)
np.save(OUT / "face_triangle_indices.npy", face_face_indices)
np.save(OUT / "face_geodesic_distances.npy", minimum_distance)

# Export isolated facial geometry.
face_mesh = trimesh.Trimesh(
    vertices=face_vertices,
    faces=face_faces,
    process=False
)
face_mesh.visual.face_colors = [190, 165, 205, 255]

face_glb = OUT / "face_only_native_mhr.glb"
face_mesh.export(face_glb)

# Export the full native mesh with the selected region highlighted.
highlight_mesh = trimesh.Trimesh(
    vertices=vertices.copy(),
    faces=faces.copy(),
    process=False
)

colors = np.tile(
    np.array([175, 175, 185, 255], dtype=np.uint8),
    (len(faces), 1)
)
colors[face_mask] = [255, 105, 75, 255]
highlight_mesh.visual.face_colors = colors

highlight_glb = OUT / "face_region_highlighted_on_full_mesh.glb"
highlight_mesh.export(highlight_glb)

# Export vertex-level data for future face-only fitting.
with (OUT / "face_vertex_mask.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "vertex_index", "x", "y", "z",
        "geodesic_distance", "selected_for_face"
    ])
    for i, p in enumerate(vertices):
        writer.writerow([
            i,
            *p.tolist(),
            float(minimum_distance[i]),
            bool(vertex_mask[i])
        ])

report = {
    "source_model": str(MODEL_PATH),
    "coordinate_system": "Native MHR rest mesh",
    "geodesic_radius": GEODESIC_RADIUS,
    "anchors": ANCHORS,
    "total_vertices": int(len(vertices)),
    "total_triangles": int(len(faces)),
    "selected_face_vertices": int(len(face_vertex_indices)),
    "selected_face_triangles": int(len(face_face_indices)),
    "connected_components": int(component_count),
    "face_bounds_min": face_vertices.min(axis=0).tolist(),
    "face_bounds_max": face_vertices.max(axis=0).tolist(),
    "production_avatar_modified": False,
    "rig_modified": False,
    "skin_weights_modified": False,
    "note": (
        "Provisional central-face mask. Ears and neck are not deliberately "
        "included. Validate boundaries visually before using for fitting."
    )
}

with (OUT / "face_mask_report.json").open("w") as f:
    json.dump(report, f, indent=2)

print("\nEXPORT COMPLETE")
print(f"Face-only mesh: {face_glb}")
print(f"Highlighted full mesh: {highlight_glb}")
print(f"Vertex mask CSV: {OUT / 'face_vertex_mask.csv'}")
print(f"Report: {OUT / 'face_mask_report.json'}")
print("\nReport:")
print(json.dumps(report, indent=2))

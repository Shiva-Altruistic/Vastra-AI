import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

data = np.load(ROOT / "vastra-evaluation/vastra.npz")
mhr = trimesh.Trimesh(
    vertices=data["original_vertices"],
    faces=data["faces"],
    process=False
)

mica_vertices = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_faces = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
).faces

# Reconstruct MICA's ordered 30-vertex lower boundary.
ids = np.load(OUT / "fresh_mica_boundary_component_1.npy")
allowed = set(map(int, ids))

edges = np.vstack([
    mica_faces[:, [0, 1]],
    mica_faces[:, [1, 2]],
    mica_faces[:, [2, 0]]
])
edges = np.sort(edges, axis=1)
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

boundary_edges = [
    (int(a), int(b))
    for (a, b), count in zip(unique_edges, counts)
    if count == 1 and int(a) in allowed and int(b) in allowed
]

adj = {}
for a, b in boundary_edges:
    adj.setdefault(a, []).append(b)
    adj.setdefault(b, []).append(a)

if any(len(adj.get(v, [])) != 2 for v in allowed):
    raise RuntimeError("MICA boundary is not one closed loop.")

start = min(allowed)
ordered = [start]
previous = None
current = start

while True:
    nxt = next(v for v in adj[current] if v != previous)
    if nxt == start:
        break
    ordered.append(nxt)
    previous, current = current, nxt

if len(ordered) != len(allowed):
    raise RuntimeError("MICA boundary ordering incomplete.")

loop = mica_vertices[np.asarray(ordered)]

# Exact closest-point query against MHR triangles.
# This does not assume a plane or a neck contour.
closest, distances, triangle_ids = (
    trimesh.proximity.closest_point_naive(mhr, loop)
)

normals = mhr.face_normals[triangle_ids]
vectors = loop - closest
normal_alignment = np.sum(
    normals * vectors, axis=1
) / np.maximum(
    np.linalg.norm(vectors, axis=1), 1e-12
)

# Find nearest MHR mesh vertices for an additional vertex-level check.
vertex_tree = cKDTree(mhr.vertices)
vertex_distances, vertex_ids = vertex_tree.query(loop)

# Also sample the MHR surface locally around the MICA boundary.
# This is a diagnostic subset, not a cut.
local_mask = np.linalg.norm(
    mhr.vertices[:, None, :] - loop[None, :, :],
    axis=2
).min(axis=1) < 0.12

local_indices = np.where(local_mask)[0]

report = {
    "MICA_boundary_count": int(len(loop)),
    "MHR_face_count": int(len(mhr.faces)),
    "surface_distance_mean_mm": float(distances.mean() * 1000),
    "surface_distance_median_mm": float(np.median(distances) * 1000),
    "surface_distance_p95_mm": float(np.percentile(distances, 95) * 1000),
    "surface_distance_max_mm": float(distances.max() * 1000),
    "vertex_distance_mean_mm": float(vertex_distances.mean() * 1000),
    "vertex_distance_median_mm": float(np.median(vertex_distances) * 1000),
    "vertex_distance_p95_mm": float(np.percentile(vertex_distances, 95) * 1000),
    "local_mhr_vertex_count_within_120mm": int(len(local_indices)),
    "per_point": []
}

for i in range(len(loop)):
    report["per_point"].append({
        "mica_vertex_id": int(ordered[i]),
        "surface_distance_mm": float(distances[i] * 1000),
        "nearest_mhr_triangle": int(triangle_ids[i]),
        "nearest_mhr_point": closest[i].tolist(),
        "nearest_mhr_vertex_id": int(vertex_ids[i]),
        "nearest_mhr_vertex_distance_mm": float(vertex_distances[i] * 1000),
        "normal_alignment": float(normal_alignment[i])
    })

report_path = OUT / "mica_to_mhr_surface_distance_report.json"
report_path.write_text(json.dumps(report, indent=2))

# Visualize the actual nearest points and connectors.
scene = trimesh.Scene()

body = mhr.copy()
body.visual.face_colors = [165, 165, 175, 130]
scene.add_geometry(body, node_name="Original_MHR")

head = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=mica_faces,
    process=False
)
head.visual.face_colors = [215, 215, 225, 210]
scene.add_geometry(head, node_name="Aligned_MICA")

def add_loop(name, points, color):
    path = trimesh.load_path(
        np.stack([points, np.roll(points, -1, axis=0)], axis=1)
    )
    path.colors = np.tile(color, (len(path.entities), 1))
    scene.add_geometry(path, node_name=name)

add_loop("MICA_boundary_GREEN", loop, [30, 230, 90, 255])
add_loop("Nearest_MHR_surface_points_RED", closest, [255, 50, 50, 255])

segments = np.stack([loop, closest], axis=1)
connectors = trimesh.load_path(segments)
connectors.colors = np.tile(
    [255, 200, 20, 255],
    (len(connectors.entities), 1)
)
scene.add_geometry(connectors, node_name="Surface_distance_YELLOW")

glb_path = OUT / "mica_to_mhr_surface_diagnostic.glb"
scene.export(glb_path)

print("\n--- MICA TO ACTUAL MHR SURFACE ---")
for key, value in report.items():
    if key != "per_point":
        if isinstance(value, float):
            print(f"{key}: {value:.3f}")
        else:
            print(f"{key}: {value}")

print("\nPer-point distances (mm):")
print(np.round(distances * 1000, 2))

print("\nGLB:", glb_path)
print("Report:", report_path)

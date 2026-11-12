import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

data = np.load(ROOT / "vastra-evaluation/vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]
joints = data["pred_joint_coords"]

mica_vertices = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_faces = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
).faces

# Selected joints for inspection, not assumed anatomical labels.
selected = [37, 38, 74, 110, 111, 112, 113, 114, 118, 119, 126]

tree = cKDTree(vertices)

print("\n--- NEAREST MHR SURFACE VERTICES ---")
for jid in selected:
    point = joints[jid]
    distances, indices = tree.query(point, k=5)
    print(
        f"\nJoint {jid}: {point}"
        f"\n  nearest surface distances (mm): "
        f"{np.round(distances * 1000, 2)}"
        f"\n  nearest vertex indices: {indices}"
    )

# Highlight local MHR surface around joints 110, 111, 112.
neck_reference_ids = [110, 111, 112]
reference_points = joints[neck_reference_ids]

distances = np.linalg.norm(
    vertices[:, None, :] - reference_points[None, :, :],
    axis=2
)
minimum_distance = distances.min(axis=1)

# Surface vertices within 10 cm of at least one reference joint.
local_mask = minimum_distance < 0.10
local_indices = np.where(local_mask)[0]

print("\nLocal MHR surface vertices within 100 mm:", len(local_indices))
print("Local surface bounds:")
print(vertices[local_indices].min(axis=0))
print(vertices[local_indices].max(axis=0))

scene = trimesh.Scene()

body = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)
body.visual.face_colors = [165, 165, 175, 100]
scene.add_geometry(body, node_name="Original_MHR")

# Show selected local surface vertices as small colored markers.
for vertex_id in local_indices[::max(1, len(local_indices)//2500)]:
    marker = trimesh.creation.icosphere(
        subdivisions=1,
        radius=0.002
    )
    marker.apply_translation(vertices[vertex_id])
    marker.visual.vertex_colors = [255, 160, 40, 255]
    scene.add_geometry(
        marker,
        node_name=f"neck_surface_vertex_{vertex_id}"
    )

# MICA head and lower boundary.
mica = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=mica_faces,
    process=False
)
mica.visual.face_colors = [215, 215, 225, 220]
scene.add_geometry(mica, node_name="Aligned_MICA")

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

loop = mica_vertices[np.asarray(ordered)]

boundary_path = trimesh.load_path(
    np.stack([loop, np.roll(loop, -1, axis=0)], axis=1)
)
boundary_path.colors = np.tile(
    [40, 230, 90, 255],
    (len(boundary_path.entities), 1)
)
scene.add_geometry(boundary_path, node_name="MICA_Lower_Boundary")

# Joint markers.
for jid in selected:
    point = joints[jid]
    marker = trimesh.creation.icosphere(
        subdivisions=3,
        radius=0.009
    )
    marker.apply_translation(point)
    marker.visual.vertex_colors = (
        [255, 50, 50, 255]
        if jid in neck_reference_ids
        else [60, 140, 255, 255]
    )
    scene.add_geometry(marker, node_name=f"joint_{jid}")

output = OUT / "neck_surface_region_diagnostic.glb"
scene.export(output)

print("\nExported:", output)
print("Orange = local MHR surface")
print("Red = joints 110, 111, 112")
print("Blue = other selected joints")
print("Green = MICA lower boundary")

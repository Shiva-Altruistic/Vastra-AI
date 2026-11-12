import numpy as np
import torch
import trimesh
import json
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT = ROOT / "phase3_2/diagnostics/face_patch"
OUT.mkdir(parents=True, exist_ok=True)

ANCHORS = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
    "left_ear": 330,
    "right_ear": 3120,
}

# Central-face extraction radii in native MHR mesh units.
RADIUS_SETS = [
    {"nose": 3.0, "left_eye": 3.0, "right_eye": 3.0},
    {"nose": 4.0, "left_eye": 4.0, "right_eye": 4.0},
    {"nose": 5.0, "left_eye": 5.0, "right_eye": 5.0},
]

print("Loading MHR mesh...")
model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
buffers = dict(model.named_buffers())

vertices = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
faces = buffers["character_torch.mesh.faces"].cpu().numpy()

# Build undirected weighted graph from mesh edges.
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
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

print("Calculating geodesic distances...")
distances = {
    name: dijkstra(graph, directed=False, indices=index)
    for name, index in ANCHORS.items()
}

# Export a full mesh with anchor markers for orientation.
scene = trimesh.Scene()
base_mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)
base_mesh.visual.vertex_colors = [170, 170, 180, 255]
scene.add_geometry(base_mesh, node_name="MHR_original_mesh")

anchor_colors = {
    "nose": [255, 0, 0, 255],
    "left_eye": [0, 255, 0, 255],
    "right_eye": [0, 100, 255, 255],
    "left_ear": [255, 180, 0, 255],
    "right_ear": [255, 0, 255, 255],
}

for name, index in ANCHORS.items():
    marker = trimesh.creation.icosphere(
        subdivisions=2,
        radius=0.65
    )
    marker.apply_translation(vertices[index])
    marker.visual.vertex_colors = anchor_colors[name]
    scene.add_geometry(marker, node_name=f"anchor_{name}")

scene.export(OUT / "mhr_mesh_with_facial_anchors.glb")

reports = []

for radius_set in RADIUS_SETS:
    mask = np.zeros(len(vertices), dtype=bool)

    for anchor_name, radius in radius_set.items():
        mask |= distances[anchor_name] <= radius

    # Keep only faces whose three vertices are in the selected region.
    face_mask = mask[faces].all(axis=1)
    selected_faces = faces[face_mask]

    if len(selected_faces) == 0:
        print("No faces selected for:", radius_set)
        continue

    used_vertices = np.unique(selected_faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used_vertices] = np.arange(len(used_vertices))

    patch_faces = remap[selected_faces]
    patch_vertices = vertices[used_vertices]

    patch = trimesh.Trimesh(
        vertices=patch_vertices,
        faces=patch_faces,
        process=False
    )

    # Color vertices according to nearest central facial anchor.
    anchor_names = ["nose", "left_eye", "right_eye"]
    anchor_distances = np.vstack([
        distances[name][used_vertices]
        for name in anchor_names
    ])
    nearest = np.argmin(anchor_distances, axis=0)

    colors = np.zeros((len(used_vertices), 4), dtype=np.uint8)
    palette = np.array([
        [255, 70, 70, 255],
        [70, 230, 100, 255],
        [70, 130, 255, 255],
    ], dtype=np.uint8)
    colors[:] = palette[nearest]
    patch.visual.vertex_colors = colors

    radius_label = str(int(radius_set["nose"]))
    glb_path = OUT / f"central_face_patch_r{radius_label}.glb"
    patch.export(glb_path)

    # Connectivity and boundary diagnostics.
    components = patch.split(only_watertight=False)
    edge_counts = np.bincount(
        np.sort(
            np.vstack([
                patch.faces[:, [0, 1]],
                patch.faces[:, [1, 2]],
                patch.faces[:, [2, 0]],
            ]),
            axis=1
        ).view([("a", np.int64), ("b", np.int64)]).ravel(),
        minlength=0
    ) if False else None

    report = {
        "radius": radius_set,
        "selected_vertices": int(len(used_vertices)),
        "selected_faces": int(len(selected_faces)),
        "connected_components": int(len(components)),
        "bounds_min": patch.vertices.min(axis=0).tolist(),
        "bounds_max": patch.vertices.max(axis=0).tolist(),
        "is_watertight": bool(patch.is_watertight),
        "file": str(glb_path),
    }
    reports.append(report)

    print(f"\nRadius {radius_label}")
    print("Vertices:", report["selected_vertices"])
    print("Faces:", report["selected_faces"])
    print("Connected components:", report["connected_components"])
    print("Watertight:", report["is_watertight"])
    print("Bounds:", report["bounds_min"], report["bounds_max"])
    print("Saved:", glb_path)

report_path = OUT / "face_patch_report.json"
report_path.write_text(json.dumps(reports, indent=2))

print("\nAnchor reference mesh:")
print(OUT / "mhr_mesh_with_facial_anchors.glb")
print("Report:", report_path)
print("\nDiagnostic extraction complete. Production GLB untouched.")

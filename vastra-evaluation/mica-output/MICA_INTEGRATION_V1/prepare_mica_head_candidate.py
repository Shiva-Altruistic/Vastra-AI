from pathlib import Path
import json
import numpy as np
import trimesh
import igl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
SOURCE = ROOT / "mica_head_surface_cut_candidate_v2.npz"
OUT = ROOT / "MICA_HEAD_PREPARATION_V1"

OUT.mkdir(parents=True, exist_ok=True)

data = np.load(SOURCE)

V = data["vertices"]
F = data["faces"]
index_map = data["index_map"]

# Reconstruct connected components.
edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])

adj = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

n_components, vertex_labels = connected_components(
    adj, directed=False
)

face_labels = vertex_labels[F[:, 0]]

expected_faces = {
    0: 4222,
    1: 3578,
    2: 1088,
    3: 1088,
}

actual_faces = {
    cid: int(np.sum(face_labels == cid))
    for cid in range(n_components)
}

if n_components != 4 or actual_faces != expected_faces:
    raise RuntimeError(
        f"Component structure changed. Found: {actual_faces}"
    )

# Component assignments from the existing classification.
component_groups = {
    "main_head_face": [0],
    "inferior_seam_side": [1],
    "left_eye": [2],
    "right_eye": [3],
}

def extract_components(component_ids):
    selected_faces = np.where(
        np.isin(face_labels, component_ids)
    )[0]

    global_faces = F[selected_faces]
    global_vertex_ids = np.unique(global_faces)

    remap = np.full(len(V), -1, dtype=np.int64)
    remap[global_vertex_ids] = np.arange(len(global_vertex_ids))

    local_vertices = V[global_vertex_ids]
    local_faces = remap[global_faces]

    source_ids = index_map[global_vertex_ids]

    return (
        local_vertices,
        local_faces,
        global_vertex_ids,
        source_ids,
        selected_faces
    )

report = {
    "source": str(SOURCE),
    "original_vertices": int(len(V)),
    "original_faces": int(len(F)),
    "components": {},
    "operations": [
        "component extraction",
        "vertex reindexing for export",
        "no geometric transformations",
        "no smoothing",
        "no remeshing",
        "no decimation"
    ]
}

# Export every component independently.
for name, component_ids in component_groups.items():
    vertices, faces, global_ids, source_ids, face_ids = (
        extract_components(component_ids)
    )

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    mesh.export(OUT / f"{name}.ply")
    mesh.export(OUT / f"{name}.obj")

    np.savez_compressed(
        OUT / f"{name}.npz",
        vertices=vertices,
        faces=faces,
        original_cut_vertex_ids=global_ids,
        original_mica_vertex_ids=source_ids,
        original_face_ids=face_ids
    )

    report["components"][name] = {
        "component_ids": component_ids,
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "boundary_loops": [
            len(loop)
            for loop in igl.boundary_loop_all(faces)
        ],
        "bounds_min": vertices.min(axis=0).tolist(),
        "bounds_max": vertices.max(axis=0).tolist()
    }

# Build a separate head candidate with both eye components.
# Keep all three shells as separate geometries in the GLB.
scene = trimesh.Scene()

for name, component_ids in {
    "main_head_face": [0],
    "left_eye": [2],
    "right_eye": [3]
}.items():
    vertices, faces, _, _, _ = extract_components(component_ids)

    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    scene.add_geometry(
        mesh,
        geom_name=name,
        node_name=name
    )

head_glb = OUT / "mica_head_with_eyes_candidate.glb"
scene.export(head_glb)

# Save combined geometry with explicit component labels.
combined_vertices = []
combined_faces = []
combined_labels = []
combined_source_ids = []
offset = 0

for cid in [0, 2, 3]:
    vertices, faces, _, source_ids, _ = extract_components([cid])

    combined_vertices.append(vertices)
    combined_faces.append(faces + offset)
    combined_labels.append(
        np.full(len(faces), cid, dtype=np.int32)
    )
    combined_source_ids.append(source_ids)

    offset += len(vertices)

np.savez_compressed(
    OUT / "mica_head_with_eyes_candidate.npz",
    vertices=np.vstack(combined_vertices),
    faces=np.vstack(combined_faces),
    component_labels=np.concatenate(combined_labels),
    original_mica_vertex_ids=np.concatenate(combined_source_ids)
)

# Retain the inferior seam-side as a separate candidate.
# No connection or deletion is performed.
report_path = OUT / "PREPARATION_REPORT.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n=== MICA HEAD PREPARATION ===")
for name, details in report["components"].items():
    print(f"\n{name}")
    print("  Vertices:", details["vertices"])
    print("  Faces:", details["faces"])
    print("  Boundary loops:", details["boundary_loops"])

print("\nHead + eyes GLB:", head_glb)
print("Combined head NPZ:", OUT / "mica_head_with_eyes_candidate.npz")
print("Report:", report_path)
print("\nOriginal source artifact was not modified.")

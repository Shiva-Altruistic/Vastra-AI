from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

root = Path.cwd()
base = root / "vastra-evaluation"
diag = root / "phase3_2/diagnostics"

npz_path = base / "vastra.npz"
obj_path = base / "vastra.obj"
mask_path = diag / "full_face_candidate/full_face_vertex_mask.npy"
triangle_mask_path = diag / "full_face_candidate/full_face_triangle_mask.npy"
report_path = diag / "full_face_candidate/full_face_candidate_report.json"
mica_path = base / "mica-output/person4_alignment/mica_head_person4_aligned.obj"

for path in [npz_path, obj_path, mask_path, triangle_mask_path, mica_path]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

data = np.load(npz_path, allow_pickle=True)
body = trimesh.load(obj_path, force="mesh", process=False)
mica = trimesh.load(mica_path, force="mesh", process=False)

vertex_mask = np.load(mask_path).astype(bool).reshape(-1)
triangle_mask = np.load(triangle_mask_path).astype(bool).reshape(-1)

native_vertices = data["original_vertices"] if "original_vertices" in data else None
faces = np.asarray(body.faces, dtype=np.int64)

print("\n=== PERSON 4 MESH ===")
print("NPZ keys:", list(data.keys()))
print("Body vertices:", len(body.vertices))
print("Body faces:", len(faces))
print("Native vertices:", None if native_vertices is None else native_vertices.shape)
print("Face mask vertices:", len(vertex_mask))
print("Face mask triangles:", len(triangle_mask))

if len(vertex_mask) != len(body.vertices):
    raise ValueError("Face vertex mask does not match Person 4 mesh topology.")
if len(triangle_mask) != len(faces):
    raise ValueError("Face triangle mask does not match Person 4 mesh topology.")

selected_faces = faces[triangle_mask]
selected_vertices = np.unique(selected_faces)

print("\n=== EXISTING CENTRAL-FACE REGION ===")
print("Selected vertices:", len(selected_vertices))
print("Selected triangles:", len(selected_faces))
print("Mask vertices selected:", int(vertex_mask.sum()))
print("Mask/triangle agreement:", np.array_equal(
    np.unique(faces[triangle_mask]), np.flatnonzero(vertex_mask)
))

# Count edges belonging to exactly one selected triangle.
edges = np.vstack([
    selected_faces[:, [0, 1]],
    selected_faces[:, [1, 2]],
    selected_faces[:, [2, 0]]
])
edges = np.sort(edges, axis=1)
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique_edges[counts == 1]

print("Boundary edges:", len(boundary_edges))

# Connected components of selected face vertices.
if len(selected_faces):
    e = np.vstack([
        selected_faces[:, [0, 1]],
        selected_faces[:, [1, 2]],
        selected_faces[:, [2, 0]]
    ])
    n = len(body.vertices)
    graph = coo_matrix(
        (np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
        shape=(n, n)
    ).tocsr()
    count, labels = connected_components(graph, directed=False)
    selected_labels = np.unique(labels[selected_vertices])
    print("Selected connected components:", len(selected_labels))

if native_vertices is not None:
    print("\n=== NATIVE MHR COORDINATES ===")
    print("Central-face bounds:")
    print(np.column_stack([
        native_vertices[vertex_mask].min(axis=0),
        native_vertices[vertex_mask].max(axis=0)
    ]))
    print("Full body bounds:")
    print(np.column_stack([
        native_vertices.min(axis=0),
        native_vertices.max(axis=0)
    ]))

print("\n=== ALIGNED MICA HEAD ===")
print("Vertices:", len(mica.vertices))
print("Faces:", len(mica.faces))
print("Bounds:")
print(mica.bounds)
print("Watertight:", mica.is_watertight)
print("Euler number:", mica.euler_number)

if report_path.exists():
    print("\n=== EXISTING FACE MASK REPORT ===")
    report = json.loads(report_path.read_text())
    print(json.dumps(report, indent=2))

print("\nInspection only. No geometry or rig files were modified.")

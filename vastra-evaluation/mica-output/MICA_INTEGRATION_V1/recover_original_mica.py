from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
SOURCE = ROOT / "mica_head_surface_cut_candidate_v2.npz"
OUT = ROOT / "MICA_SURFACE_RECOVERY_V1"

OUT.mkdir(parents=True, exist_ok=True)

print("[1/6] Loading source...", flush=True)

with np.load(SOURCE) as data:
    V = data["vertices"].copy()
    F = data["faces"].copy()
    index_map = data["index_map"].copy()

print("Cut vertices:", V.shape, flush=True)
print("Cut faces:", F.shape, flush=True)

print("[2/6] Reconstructing original vertex coordinates...", flush=True)

if V.shape != (5129, 3) or F.shape != (9976, 3):
    raise ValueError("Unexpected source mesh dimensions.")

if index_map.shape != (len(V),):
    raise ValueError("Unexpected index_map dimensions.")

if index_map.min() < 0 or index_map.max() >= 5023:
    raise ValueError("Invalid original vertex IDs.")

V_original = np.zeros((5023, 3), dtype=np.float64)
counts = np.zeros(5023, dtype=np.int64)

np.add.at(V_original, index_map, V)
np.add.at(counts, index_map, 1)

if np.any(counts == 0):
    raise ValueError("Some original vertex IDs are missing.")

V_original /= counts[:, None]

reconstruction_error = np.linalg.norm(
    V - V_original[index_map], axis=1
)

F_original = index_map[F]

print("Maximum duplicate-coordinate error:",
      reconstruction_error.max(), flush=True)

print("[3/6] Building vertex adjacency...", flush=True)

edges = np.vstack((
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
))

rows = np.concatenate((edges[:, 0], edges[:, 1]))
cols = np.concatenate((edges[:, 1], edges[:, 0]))

adjacency = coo_matrix(
    (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

n_components, vertex_labels = connected_components(
    adjacency, directed=False
)

face_labels = vertex_labels[F[:, 0]]

print("Connected components:", n_components, flush=True)

print("[4/6] Saving reconstructed original mesh as NPZ...", flush=True)

np.savez_compressed(
    OUT / "original_mica_reconstructed.npz",
    vertices=V_original,
    faces=F_original
)

def write_obj(path, vertices, faces):
    with open(path, "w") as f:
        for x, y, z in vertices:
            f.write(f"v {x:.12f} {y:.12f} {z:.12f}\n")

        for a, b, c in faces:
            f.write(f"f {a+1} {b+1} {c+1}\n")

print("[5/6] Exporting OBJ diagnostics...", flush=True)

write_obj(
    OUT / "original_mica_reconstructed.obj",
    V_original,
    F_original
)

report = {
    "original_vertices": int(len(V_original)),
    "original_faces": int(len(F_original)),
    "cut_vertices": int(len(V)),
    "cut_faces": int(len(F)),
    "max_duplicate_coordinate_error": float(
        reconstruction_error.max()
    ),
    "components": {}
}

for cid in range(n_components):
    face_ids = np.where(face_labels == cid)[0]
    component_faces = F[face_ids]
    vertex_ids = np.unique(component_faces)

    local_vertices = V[vertex_ids]
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[vertex_ids] = np.arange(len(vertex_ids))
    local_faces = remap[component_faces]

    name = f"component_{cid}"

    write_obj(
        OUT / f"{name}.obj",
        local_vertices,
        local_faces
    )

    report["components"][name] = {
        "vertices": int(len(local_vertices)),
        "faces": int(len(local_faces)),
        "centroid": local_vertices.mean(axis=0).tolist(),
        "bounds_min": local_vertices.min(axis=0).tolist(),
        "bounds_max": local_vertices.max(axis=0).tolist()
    }

print("[6/6] Saving report...", flush=True)

(OUT / "RECOVERY_REPORT.json").write_text(
    json.dumps(report, indent=2)
)

print("\n=== RECOVERY COMPLETE ===", flush=True)
print(json.dumps(report, indent=2), flush=True)
print("Output:", OUT, flush=True)

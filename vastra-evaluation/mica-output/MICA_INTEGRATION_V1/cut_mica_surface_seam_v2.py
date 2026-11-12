import numpy as np
import igl
import trimesh
from collections import defaultdict

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{P}/mica_head_person4_aligned.obj",
    force="mesh", process=False
)
V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

D = np.load(f"{P}/surface_seam_path_simplified.npz")
path = D["path_vertex_ids"].astype(np.int64)

if not bool(D["is_valid_simple_loop"]):
    raise RuntimeError("Invalid seam path; refusing cut")

# Map each undirected edge to its incident face-edge positions.
edge_faces = defaultdict(list)

for fi, face in enumerate(F):
    for corner in range(3):
        # Confirmed libigl convention:
        # C[fi, corner] marks F[fi, corner] -> F[fi, (corner+1)%3].
        a = int(face[corner])
        b = int(face[(corner + 1) % 3])
        edge_faces[tuple(sorted((a, b)))].append((fi, corner))

C = np.zeros((len(F), 3), dtype=bool)
seam_edges = np.sort(
    np.column_stack((path, np.roll(path, -1))), axis=1
)

for edge in seam_edges:
    key = tuple(map(int, edge))
    incident = edge_faces.get(key, [])

    if len(incident) != 2:
        raise RuntimeError(
            f"Seam edge {key} has {len(incident)} incident faces"
        )

    for fi, corner in incident:
        C[fi, corner] = True

print("Seam edges:", len(seam_edges))
print("Marked face-edge flags:", int(C.sum()))

Vn, Fn, I = igl.cut_mesh(
    V, F.astype(np.int64), C
)

Fn = np.asarray(Fn, dtype=np.int64)
cut_mesh = trimesh.Trimesh(
    vertices=Vn, faces=Fn, process=False
)

components = cut_mesh.split(only_watertight=False)

all_edges = np.sort(np.vstack((
    Fn[:, [0, 1]], Fn[:, [1, 2]], Fn[:, [2, 0]]
)), axis=1)
_, edge_counts = np.unique(
    all_edges, axis=0, return_counts=True
)

loops = igl.boundary_loop_all(Fn)

print("\nCORRECTED CUT VALIDATION")
print("Vertices:", len(Vn))
print("Faces:", len(Fn))
print("Connected components:", len(components))
print("Component face sizes:",
      sorted([len(c.faces) for c in components], reverse=True))
print("Boundary edges:", int(np.sum(edge_counts == 1)))
print("Non-manifold edges:", int(np.sum(edge_counts > 2)))
print("Boundary loops:", len(loops))
print("Boundary loop sizes:",
      sorted([len(x) for x in loops], reverse=True))
print("Winding consistent:", cut_mesh.is_winding_consistent)

np.savez_compressed(
    f"{P}/mica_head_surface_cut_candidate_v2.npz",
    vertices=np.asarray(Vn),
    faces=Fn,
    index_map=np.asarray(I),
    seam_path_vertex_ids=path,
    seam_edges=seam_edges,
    cut_flags=C
)

print("\nSaved mica_head_surface_cut_candidate_v2.npz")

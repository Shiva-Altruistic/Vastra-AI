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
F = np.asarray(mesh.faces, dtype=np.int32)

D = np.load(f"{P}/surface_seam_path_simplified.npz")
path = D["path_vertex_ids"].astype(np.int64)

if not bool(D["is_valid_simple_loop"]):
    raise RuntimeError("Refusing to cut: seam loop validation failed")

# Build edge -> incident face/local-edge mapping.
# C[face, corner] marks the edge opposite that corner.
edge_faces = defaultdict(list)

for fi, face in enumerate(F):
    for corner in range(3):
        edge = tuple(sorted((
            int(face[(corner + 1) % 3]),
            int(face[(corner + 2) % 3])
        )))
        edge_faces[edge].append((fi, corner))

C = np.zeros((len(F), 3), dtype=bool)
seam_edges = np.sort(
    np.column_stack((path, np.roll(path, -1))), axis=1
)

for edge in seam_edges:
    key = tuple(map(int, edge))
    incident = edge_faces.get(key, [])
    if len(incident) != 2:
        raise RuntimeError(
            f"Seam edge {key} has {len(incident)} incident faces, expected 2"
        )
    for fi, corner in incident:
        C[fi, corner] = True

print("Input vertices:", len(V))
print("Input faces:", len(F))
print("Seam edges marked:", int(C.sum() // 2))
print("Cut flags:", int(C.sum()))

# Perform the topology cut. Original mesh and V3 candidate are untouched.
result = igl.cut_mesh(V, F, C)
if not isinstance(result, tuple) or len(result) != 3:
    raise RuntimeError(f"Unexpected cut_mesh result: {type(result)}")

Vn, Fn, I = result
Vn = np.asarray(Vn, dtype=np.float64)
Fn = np.asarray(Fn, dtype=np.int32)
I = np.asarray(I)

print("\nCUT OUTPUT")
print("Vertices:", Vn.shape)
print("Faces:", Fn.shape)
print("Index map:", I.shape)

cut_mesh = trimesh.Trimesh(vertices=Vn, faces=Fn, process=False)
print("Connected components:", len(cut_mesh.split(only_watertight=False)))
print("Boundary edges:", len(cut_mesh.edges_boundary))
print("Non-manifold edges:", int(np.sum(cut_mesh.edges_unique_counts > 2)))
print("Winding consistent:", cut_mesh.is_winding_consistent)

loops = igl.boundary_loop_all(Fn)
print("Boundary loops:", len(loops))
print("Boundary loop lengths:", [len(x) for x in loops])

np.savez_compressed(
    f"{P}/mica_head_surface_cut_candidate.npz",
    vertices=Vn,
    faces=Fn,
    index_map=I,
    seam_path_vertex_ids=path,
    seam_edges=seam_edges,
    cut_flags=C
)
print("\nSaved: mica_head_surface_cut_candidate.npz")

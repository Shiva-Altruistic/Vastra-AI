import numpy as np
import trimesh
import igl
from collections import defaultdict, Counter

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{P}/mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)
V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int32)

d = np.load(f"{P}/v31_triangle_path_simplified.npz")
path = d["face_path"].astype(int)

if path[0] != path[-1]:
    raise RuntimeError("Seam path is not closed")

# Map each undirected mesh edge to its face and local edge index.
edge_faces = defaultdict(list)
for fi, tri in enumerate(F):
    for ei, (a, b) in enumerate(((tri[0], tri[1]),
                                 (tri[1], tri[2]),
                                 (tri[2], tri[0]))):
        edge_faces[tuple(sorted((int(a), int(b))))].append((fi, ei))

# Mark the shared edge for each consecutive face pair.
C = np.zeros((len(F), 3), dtype=bool)
selected_edges = []

for a, b in zip(path[:-1], path[1:]):
    common = [
        edge for edge, owners in edge_faces.items()
        if len(owners) == 2 and
        {owners[0][0], owners[1][0]} == {int(a), int(b)}
    ]
    if len(common) != 1:
        raise RuntimeError(f"Expected one shared edge for faces {a}, {b}; got {len(common)}")

    edge = common[0]
    selected_edges.append(edge)
    for fi, ei in edge_faces[edge]:
        C[fi, ei] = True

# Verify the selected edges form one simple closed cycle.
degree = Counter()
for a, b in selected_edges:
    degree[a] += 1
    degree[b] += 1

bad_vertices = {v: n for v, n in degree.items() if n != 2}
if bad_vertices:
    raise RuntimeError(f"Seam edge graph is not a simple loop: {len(bad_vertices)} invalid vertices")

if len(set(selected_edges)) != len(selected_edges):
    raise RuntimeError("Duplicate selected seam edges")

# Every face on the seam must have exactly two selected edges.
face_counts = C.sum(axis=1)
bad_faces = np.where(face_counts > 0)[0][face_counts[face_counts > 0] != 2]
if len(bad_faces):
    raise RuntimeError(f"{len(bad_faces)} seam faces do not have exactly two cut edges")

print("Pre-cut validation passed")
print("Selected seam edges:", len(selected_edges))
print("Seam vertices:", len(degree))
print("Invalid seam vertices:", len(bad_vertices))
print("Seam faces:", int(np.sum(face_counts > 0)))

# Perform the cut; preserve original input mesh.
Vn, Fn, I = igl.cut_mesh(V, F, C)

Vn = np.asarray(Vn)
Fn = np.asarray(Fn, dtype=np.int32)

result = trimesh.Trimesh(vertices=Vn, faces=Fn, process=False)
result.export(f"{P}/mica_head_person4_v31_cut.obj")

unique_edges, inverse, counts = np.unique(
    np.sort(result.edges, axis=1),
    axis=0,
    return_inverse=True,
    return_counts=True
)
boundary_count = int(np.sum(counts == 1))
nonmanifold_count = int(np.sum(counts > 2))

loops = igl.boundary_loop_all(Fn)

np.savez_compressed(
    f"{P}/mica_head_person4_v31_cut.npz",
    vertices=Vn,
    faces=Fn,
    vertex_mapping=np.asarray(I)
)

print("\nCUT RESULT")
print("Vertices:", len(Vn))
print("Faces:", len(Fn))
print("Boundary edges:", boundary_count)
print("Non-manifold edges:", nonmanifold_count)
print("Boundary loops:", len(loops))
print("Boundary loop lengths:", [len(x) for x in loops])
print("Connected components:", len(result.split(only_watertight=False)))
print("Saved: mica_head_person4_v31_cut.obj")
print("Saved: mica_head_person4_v31_cut.npz")

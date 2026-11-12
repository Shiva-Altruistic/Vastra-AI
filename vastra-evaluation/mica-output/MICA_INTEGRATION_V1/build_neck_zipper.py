import numpy as np
import igl
import trimesh
from collections import Counter

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

# Load the cut MICA candidate and select the head-side seam.
C = np.load(f"{P}/mica_head_surface_cut_candidate_v2.npz")
Vmica = C["vertices"]
Fmica = C["faces"].astype(np.int64)
I = C["index_map"]

loops = igl.boundary_loop_all(Fmica)
A_ids = np.asarray(loops[1], dtype=np.int64)
A = Vmica[A_ids]

# Load the actual MHR body vertices and ordered boundary IDs.
W = np.load(f"{P}/person4_mhr_skinning.npz")
Vmhr = W["person4_original_vertices"].astype(np.float64)
mhr_ids = np.load(f"{P}/ordered_seam_correspondence.npz")
B_ids = mhr_ids["mhr_boundary_vertex_ids"].astype(np.int64)
B = Vmhr[B_ids]

# Verify correspondence points use the same MHR vertex positions.
saved_B = mhr_ids["mhr_boundary_points"]
if np.max(np.linalg.norm(B - saved_B, axis=1)) > 1e-5:
    raise RuntimeError("MHR boundary points do not match skinning vertices")

# Arc-length parameterization for each closed boundary.
def closed_parameter(points):
    lengths = np.linalg.norm(
        np.roll(points, -1, axis=0) - points, axis=1
    )
    perimeter = lengths.sum()
    return np.concatenate(([0.0], np.cumsum(lengths[:-1]))) / perimeter, perimeter

ta, perimeter_a = closed_parameter(A)
tb, perimeter_b = closed_parameter(B)

# Recover the best cyclic phase from the earlier comparison.
cmp = np.load(f"{P}/neck_seam_comparison.npz")
phase = float(cmp["best_shift"]) / 512.0
reverse = bool(cmp["best_reverse"])

if reverse:
    raise RuntimeError("Unexpected reversed orientation; inspect correspondence")

# B parameter s corresponds to A parameter (s + phase) mod 1.
# Find the pair of actual vertices whose phase-adjusted positions align best.
best = None
for i in range(len(A)):
    for j in range(len(B)):
        error = abs(((tb[j] + phase - ta[i] + 0.5) % 1.0) - 0.5)
        if best is None or error < best[0]:
            best = (error, i, j)

phase_error, start_a, start_b = best

A_ids = np.roll(A_ids, -start_a)
A = Vmica[A_ids]
B_ids = np.roll(B_ids, -start_b)
B = Vmhr[B_ids]

# Recompute normalized progress from the selected start vertices.
def progress(points):
    lengths = np.linalg.norm(
        np.roll(points, -1, axis=0) - points, axis=1
    )
    return np.concatenate(([0.0], np.cumsum(lengths))) / lengths.sum()

pa = progress(A)
pb = progress(B)

# Variable-step zipper triangulation.
na, nb = len(A), len(B)
faces = []
i = j = 0

while i < na or j < nb:
    next_a = pa[i + 1] if i < na else np.inf
    next_b = pb[j + 1] if j < nb else np.inf

    ai = i % na
    bj = j % nb
    bi = na + bj

    if next_a <= next_b:
        an = (i + 1) % na
        faces.append([ai, an, bi])
        i += 1
    else:
        bn = na + ((j + 1) % nb)
        faces.append([ai, bn, bi])
        j += 1

faces = np.asarray(faces, dtype=np.int64)
vertices = np.vstack((A, B))

# Check strip topology: every internal edge must occur twice,
# and only the two original boundary loops may occur once.
edges = np.sort(np.vstack((
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]]
)), axis=1)
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

boundary_edges = unique_edges[counts == 1]
nonmanifold_edges = unique_edges[counts > 2]

expected_boundary = {
    tuple(sorted((i, (i + 1) % na))) for i in range(na)
}
expected_boundary |= {
    tuple(sorted((na + j, na + (j + 1) % nb))) for j in range(nb)
}
actual_boundary = set(map(tuple, boundary_edges.tolist()))

print("MICA boundary vertices:", na)
print("MHR boundary vertices:", nb)
print("MICA perimeter:", perimeter_a)
print("MHR perimeter:", perimeter_b)
print("Perimeter ratio:", perimeter_a / perimeter_b)
print("Best phase alignment error:", phase_error)
print("Zipper triangles:", len(faces))
print("Boundary edges:", len(boundary_edges))
print("Expected boundary edges:", len(expected_boundary))
print("Boundary matches expected loops:", actual_boundary == expected_boundary)
print("Non-manifold edges:", len(nonmanifold_edges))

strip = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
print("Strip winding consistent:", strip.is_winding_consistent)
print("Strip components:", len(strip.split(only_watertight=False)))

np.savez_compressed(
    f"{P}/neck_zipper_candidate.npz",
    vertices=vertices,
    faces=faces,
    mica_boundary_vertex_ids=A_ids,
    mhr_boundary_vertex_ids=B_ids,
    mica_cut_vertex_ids=A_ids,
    mhr_original_vertex_ids=B_ids,
    phase=phase,
    phase_error=phase_error
)
print("Saved neck_zipper_candidate.npz")

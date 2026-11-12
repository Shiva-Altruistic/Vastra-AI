import json
import numpy as np
import trimesh
from pathlib import Path
from collections import Counter, defaultdict, deque
from scipy.spatial import cKDTree

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
DEST = OUT / "MICA_RESTORATION_V1"
DEST.mkdir(exist_ok=True)

d = np.load(OUT / "mica_head_surface_cut_candidate_v2.npz")
V = d["vertices"].astype(np.float64)
F = d["faces"].astype(np.int64)

# Build edge ownership and find boundary loops.
def get_topology(vertices, faces):
    edge_faces = defaultdict(list)
    for fi, tri in enumerate(faces):
        for a, b in ((tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])):
            edge_faces[tuple(sorted((int(a),int(b))))].append(fi)

    boundary_edges = [e for e, fs in edge_faces.items() if len(fs) == 1]
    adj = defaultdict(set)
    for a,b in boundary_edges:
        adj[a].add(b)
        adj[b].add(a)

    unseen = set(adj)
    loops = []
    while unseen:
        start = min(unseen)
        comp = {start}
        stack = [start]
        unseen.remove(start)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v in unseen:
                    unseen.remove(v)
                    comp.add(v)
                    stack.append(v)
        loops.append(comp)

    # Face components through shared edges.
    face_adj = defaultdict(set)
    for fs in edge_faces.values():
        if len(fs) == 2:
            a,b = fs
            face_adj[a].add(b)
            face_adj[b].add(a)

    labels = np.full(len(faces), -1, dtype=np.int32)
    sizes = []
    for seed in range(len(faces)):
        if labels[seed] >= 0:
            continue
        cid = len(sizes)
        q = deque([seed])
        labels[seed] = cid
        count = 0
        while q:
            f = q.popleft()
            count += 1
            for nb in face_adj[f]:
                if labels[nb] < 0:
                    labels[nb] = cid
                    q.append(nb)
        sizes.append(count)

    return edge_faces, loops, labels, sizes

edge_faces, loops, labels, sizes = get_topology(V, F)
main_loops = sorted([x for x in loops if len(x) == 106], key=lambda x: min(x))

if len(main_loops) != 2:
    raise RuntimeError(f"Expected two 106-point loops; found {len(main_loops)}")

loop_a = np.array(sorted(main_loops[0]), dtype=np.int64)
loop_b = np.array(sorted(main_loops[1]), dtype=np.int64)

# Match the two coincident contours geometrically.
tree = cKDTree(V[loop_a])
dist, nearest = tree.query(V[loop_b])
if dist.max() > 1e-8:
    raise RuntimeError(
        f"Cut loops are not coincident enough to weld safely: max={dist.max()}"
    )

# Ensure one-to-one correspondence.
if len(np.unique(nearest)) != len(loop_a):
    raise RuntimeError("Cut loop correspondence is not one-to-one.")

# Weld only the duplicated cut-loop vertices.
remap = np.arange(len(V), dtype=np.int64)
remap[loop_b] = loop_a[nearest]
F2 = remap[F]

# Reject degenerate triangles.
degenerate = (
    (F2[:,0] == F2[:,1]) |
    (F2[:,1] == F2[:,2]) |
    (F2[:,2] == F2[:,0])
)
if degenerate.any():
    raise RuntimeError(f"Welding created {int(degenerate.sum())} degenerate faces.")

# Preserve all vertex coordinates and original face count.
edge_faces2, loops2, labels2, sizes2 = get_topology(V, F2)
boundary_edges2 = [e for e, fs in edge_faces2.items() if len(fs) == 1]
nonmanifold_edges = [e for e, fs in edge_faces2.items() if len(fs) > 2]

# Boundary-loop summary.
loop_summary = []
for comp in sorted(loops2, key=len, reverse=True):
    ids = np.asarray(sorted(comp), dtype=np.int64)
    loop_summary.append({
        "vertex_count": int(len(ids)),
        "centroid_export": V[ids].mean(axis=0).tolist(),
        "bounds_min_export": V[ids].min(axis=0).tolist(),
        "bounds_max_export": V[ids].max(axis=0).tolist()
    })

# Save restored candidate.
np.savez_compressed(
    DEST / "mica_head_restored_v1.npz",
    vertices=V,
    faces=F2,
    original_vertex_count=np.array([len(V)]),
    original_face_count=np.array([len(F)]),
    welded_loop_a=loop_a,
    welded_loop_b=loop_b,
    loop_b_to_a=loop_a[nearest]
)

mesh = trimesh.Trimesh(vertices=V, faces=F2, process=False)
mesh.export(DEST / "mica_head_restored_v1.obj")

report = {
    "candidate": "MICA Head Restored V1",
    "operation": "Weld coincident duplicated 106-vertex cut loops",
    "welded_vertex_pairs": int(len(loop_a)),
    "maximum_pair_distance_mm": float(dist.max() * 1000),
    "original_vertices": int(len(V)),
    "original_faces": int(len(F)),
    "output_faces": int(len(F2)),
    "degenerate_faces": int(degenerate.sum()),
    "face_connected_component_count": int(len(sizes2)),
    "face_component_sizes": sorted(map(int, sizes2), reverse=True),
    "boundary_edge_count": int(len(boundary_edges2)),
    "boundary_loop_count": int(len(loops2)),
    "boundary_loops": loop_summary,
    "nonmanifold_edge_count": int(len(nonmanifold_edges)),
    "watertight": bool(mesh.is_watertight),
    "winding_consistent": bool(mesh.is_winding_consistent),
    "source_geometry_positions_changed": False,
    "source_files_modified": False,
    "status": "RESTORED_CANDIDATE_REQUIRES_BOUNDARY_CLASSIFICATION"
}

(DEST / "restoration_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("\nSaved:", DEST / "mica_head_restored_v1.obj")
print("Saved:", DEST / "mica_head_restored_v1.npz")
print("Saved:", DEST / "restoration_report.json")

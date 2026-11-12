from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
PROJECT = Path(".")
OUT = ROOT / "NECK_STITCH_V1"
OUT.mkdir(parents=True, exist_ok=True)

MHR_FILE = PROJECT / "vastra-evaluation/vastra.npz"
MICA_FILE = ROOT / "mica_head_surface_cut_candidate_v2.npz"
SEAM_FILE = ROOT / "ordered_seam_correspondence.npz"
MASK_RELATIVE = Path(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
)

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

def find_mask():
    candidates = [
        PROJECT / MASK_RELATIVE,
        ROOT / MASK_RELATIVE,
        ROOT.parent / MASK_RELATIVE,
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = list(PROJECT.rglob("full_face_triangle_mask.npy"))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        "Could not find full_face_triangle_mask.npy. "
        "Expected phase3_2/diagnostics/full_face_candidate/"
    )

def transform(points):
    return np.asarray(points) @ R + T

def face_components(faces):
    """Connected components of a triangle mesh, based on shared edges."""
    faces = np.asarray(faces, dtype=np.int64)
    n = len(faces)
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    owners = np.tile(np.arange(n), 3)
    edges = np.sort(edges, axis=1)

    unique_edges, inverse = np.unique(
        edges, axis=0, return_inverse=True
    )

    order = np.argsort(inverse)
    sorted_inverse = inverse[order]
    sorted_owners = owners[order]

    rows, cols = [], []
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_inverse)) + 1]
    ends = np.r_[starts[1:], len(sorted_inverse)]

    for s, e in zip(starts, ends):
        fs = np.unique(sorted_owners[s:e])
        if len(fs) > 1:
            for f in fs[1:]:
                rows.extend([int(fs[0]), int(f)])
                cols.extend([int(f), int(fs[0])])

    adjacency = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n)
    ).tocsr()

    count, labels = connected_components(
        adjacency, directed=False, return_labels=True
    )
    return [np.flatnonzero(labels == i) for i in range(count)]

def boundary_loops(faces):
    """Return ordered vertex loops from edges used by exactly one face."""
    faces = np.asarray(faces, dtype=np.int64)
    directed = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(directed, axis=1)

    _, inverse, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    boundary_directed = directed[counts[inverse] == 1]

    graph = {}
    for a, b in boundary_directed:
        graph.setdefault(int(a), set()).add(int(b))
        graph.setdefault(int(b), set()).add(int(a))

    if not graph:
        return []

    bad = {v: len(nbrs) for v, nbrs in graph.items() if len(nbrs) != 2}
    if bad:
        raise RuntimeError(
            f"Boundary is not a collection of simple loops; "
            f"{len(bad)} vertices do not have degree 2. "
            f"Examples: {list(bad.items())[:8]}"
        )

    remaining = set(graph)
    loops = []

    while remaining:
        start = min(remaining)
        loop = [start]
        previous = None
        current = start

        while True:
            options = graph[current] - (
                {previous} if previous is not None else set()
            )
            nxt = min(options)
            if nxt == start:
                break
            if nxt in loop:
                raise RuntimeError("Boundary traversal encountered a repeated vertex.")
            loop.append(nxt)
            previous, current = current, nxt

        loops.append(np.asarray(loop, dtype=np.int64))
        remaining.difference_update(loop)

    return loops

def perimeter(points):
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())

def resample_closed(points, count=256):
    points = np.asarray(points, dtype=float)
    closed = np.vstack([points, points[0]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= 1e-12:
        raise RuntimeError("Cannot resample a zero-length boundary.")
    targets = np.linspace(0, cumulative[-1], count, endpoint=False)
    result = np.column_stack([
        np.interp(targets, cumulative, closed[:, axis])
        for axis in range(3)
    ])
    return result

def align_loops(body_ids, mica_ids, body_vertices, mica_vertices):
    body_points = body_vertices[body_ids]
    best = None

    for reverse in (False, True):
        candidate_base = mica_ids[::-1] if reverse else mica_ids.copy()

        for shift in range(len(candidate_base)):
            candidate = np.roll(candidate_base, shift)
            a = resample_closed(body_points, 256)
            b = resample_closed(mica_vertices[candidate], 256)
            distances = np.linalg.norm(a - b, axis=1)
            score = float(np.mean(distances))

            if best is None or score < best["score"]:
                best = {
                    "ids": candidate.copy(),
                    "score": score,
                    "reverse": reverse,
                    "shift": shift,
                    "mean": float(np.mean(distances)),
                    "p95": float(np.percentile(distances, 95)),
                    "max": float(np.max(distances)),
                }

    return best

def zipper_faces(body_ids, mica_ids, body_offset, mica_offset,
                 body_vertices, mica_vertices):
    """
    Triangulate between two closed loops with different vertex counts.
    The loop vertices are retained; no source vertex is moved.
    """
    a = body_ids + body_offset
    b = mica_ids + mica_offset
    na, nb = len(a), len(b)

    pa = body_vertices[body_ids]
    pb = mica_vertices[mica_ids]

    la = np.linalg.norm(np.roll(pa, -1, axis=0) - pa, axis=1)
    lb = np.linalg.norm(np.roll(pb, -1, axis=0) - pb, axis=1)

    ca = np.r_[0.0, np.cumsum(la)] / max(float(la.sum()), 1e-12)
    cb = np.r_[0.0, np.cumsum(lb)] / max(float(lb.sum()), 1e-12)

    i = j = 0
    faces = []

    while i < na or j < nb:
        next_a = ca[i + 1] if i < na else float("inf")
        next_b = cb[j + 1] if j < nb else float("inf")

        ai = i % na
        bj = j % nb

        if next_a <= next_b:
            an = (i + 1) % na
            # Reverse the body boundary edge in the bridge face.
            faces.append([a[an], a[ai], b[bj]])
            i += 1
        else:
            bn = (j + 1) % nb
            # Reverse the MICA boundary edge in the bridge face.
            faces.append([a[ai], b[bn], b[bj]])
            j += 1

    return np.asarray(faces, dtype=np.int64)

for p in (MHR_FILE, MICA_FILE, SEAM_FILE):
    require_file(p)

mask_file = find_mask()
print("Using face-removal mask:", mask_file)

mhr = np.load(MHR_FILE, allow_pickle=True)
mica = np.load(MICA_FILE, allow_pickle=True)
seam = np.load(SEAM_FILE, allow_pickle=True)

mhr_vertices = np.asarray(mhr["vertices"], dtype=np.float64)
mhr_faces = np.asarray(mhr["faces"], dtype=np.int64)

mica_native = np.asarray(mica["vertices"], dtype=np.float64)
mica_vertices = transform(mica_native)
mica_faces = np.asarray(mica["faces"], dtype=np.int64)

mask = np.asarray(np.load(mask_file), dtype=bool).reshape(-1)
if len(mask) != len(mhr_faces):
    raise RuntimeError(
        f"Face mask length {len(mask)} does not match "
        f"MHR face count {len(mhr_faces)}"
    )

body_faces = mhr_faces[~mask]
body_boundary_ids = np.asarray(
    seam["mhr_boundary_vertex_ids"], dtype=np.int64
)
if len(np.unique(body_boundary_ids)) != 178:
    raise RuntimeError("Expected 178 unique MHR boundary vertex IDs.")

body_loops = boundary_loops(body_faces)
body_loop_matches = [
    loop for loop in body_loops
    if set(loop.tolist()) == set(body_boundary_ids.tolist())
]
if len(body_loop_matches) != 1:
    raise RuntimeError(
        f"Could not uniquely identify the 178-point MHR neck loop. "
        f"Found {len(body_loop_matches)} exact matches. "
        f"Boundary loop sizes: {[len(x) for x in body_loops]}"
    )
body_loop = body_loop_matches[0]

# Identify original MICA face components.
mica_components = face_components(mica_faces)
component_info = []

for cid, face_ids in enumerate(mica_components):
    component_faces = mica_faces[face_ids]
    loops = boundary_loops(component_faces)
    loop_sizes = sorted(len(x) for x in loops)
    component_info.append({
        "component_id": cid,
        "face_count": int(len(face_ids)),
        "boundary_loop_sizes": loop_sizes,
        "face_ids": face_ids,
        "loops": loops,
    })

print("\nOriginal MICA components:")
for item in component_info:
    print(
        f"  component {item['component_id']}: "
        f"{item['face_count']} faces; "
        f"boundary loops {item['boundary_loop_sizes']}"
    )

# The intended provisional head component must have a 106-point boundary.
candidates = [
    item for item in component_info
    if 106 in item["boundary_loop_sizes"]
]
if not candidates:
    raise RuntimeError(
        "No original MICA component has a 106-point boundary. "
        "Do not use the restored mesh; inspect the original cut candidate."
    )

primary = max(candidates, key=lambda item: item["face_count"])
mica_loop_matches = [
    loop for loop in primary["loops"] if len(loop) == 106
]
if len(mica_loop_matches) != 1:
    raise RuntimeError(
        f"Expected one 106-point loop in selected component; "
        f"found {len(mica_loop_matches)}."
    )
mica_loop = mica_loop_matches[0]

print(
    f"\nSelected provisional primary MICA component "
    f"{primary['component_id']} with {primary['face_count']} faces."
)

# Confirm that the cut candidate's seam path corresponds to this boundary.
seam_path = np.asarray(mica["seam_path_vertex_ids"], dtype=np.int64)
if len(seam_path) != 106:
    raise RuntimeError(f"Expected 106 seam path IDs; found {len(seam_path)}.")

if set(seam_path.tolist()) != set(mica_loop.tolist()):
    print(
        "NOTE: seam_path_vertex_ids are not identical to the extracted "
        "106-point boundary loop. The extracted mesh boundary will be used."
    )

# Match the MICA and MHR loops geometrically.
alignment = align_loops(
    body_loop, mica_loop, mhr_vertices, mica_vertices
)
mica_loop_aligned = alignment["ids"]

print("\nBoundary alignment:")
print(f"  Mean sampled distance: {alignment['mean'] * 1000:.2f} mm")
print(f"  P95 sampled distance:  {alignment['p95'] * 1000:.2f} mm")
print(f"  Maximum sampled distance: {alignment['max'] * 1000:.2f} mm")
print(f"  Reversed MICA loop: {alignment['reverse']}")
print(f"  Cyclic shift: {alignment['shift']}")

# Construct one combined primary mesh.
mhr_count = len(mhr_vertices)
mica_count = len(mica_vertices)

body_faces_combined = body_faces.copy()
primary_faces = mica_faces[primary["face_ids"]] + mhr_count

bridge_faces = zipper_faces(
    body_loop,
    mica_loop_aligned,
    0,
    mhr_count,
    mhr_vertices,
    mica_vertices
)

combined_vertices = np.vstack([mhr_vertices, mica_vertices])
combined_faces = np.vstack([
    body_faces_combined,
    primary_faces,
    bridge_faces
])

# Validate geometry before export.
tri = combined_vertices[combined_faces]
areas = 0.5 * np.linalg.norm(
    np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]),
    axis=1
)
degenerate_count = int(np.count_nonzero(areas < 1e-12))

edge_array = np.vstack([
    combined_faces[:, [0, 1]],
    combined_faces[:, [1, 2]],
    combined_faces[:, [2, 0]]
])
edge_array = np.sort(edge_array, axis=1)
_, edge_counts = np.unique(edge_array, axis=0, return_counts=True)
nonmanifold_count = int(np.count_nonzero(edge_counts > 2))
boundary_edge_count = int(np.count_nonzero(edge_counts == 1))

mesh = trimesh.Trimesh(
    vertices=combined_vertices,
    faces=combined_faces,
    process=False
)

# Preserve all other original MICA components as separate scene objects.
scene = trimesh.Scene()
scene.add_geometry(mesh, geom_name="MHR_Body_with_MICA_Primary_Head_Stitched")

preserved_components = []
for item in component_info:
    if item["component_id"] == primary["component_id"]:
        continue

    f = mica_faces[item["face_ids"]]
    preserved = trimesh.Trimesh(
        vertices=mica_vertices,
        faces=f,
        process=False
    )
    name = f"MICA_PRESERVED_COMPONENT_{item['component_id']}"
    scene.add_geometry(preserved, geom_name=name)
    preserved_components.append({
        "component_id": int(item["component_id"]),
        "face_count": int(len(f)),
        "scene_name": name,
        "boundary_loop_sizes": item["boundary_loop_sizes"],
    })

glb_path = OUT / "vastra_neck_stitched_v1.glb"
obj_path = OUT / "vastra_neck_stitched_v1.obj"
report_path = OUT / "neck_stitch_report.json"

scene.export(glb_path)
mesh.export(obj_path)

report = {
    "status": "PROVISIONAL_NECK_STITCH_GEOMETRY_CANDIDATE",
    "source_files": {
        "mhr": str(MHR_FILE),
        "mica_original_cut": str(MICA_FILE),
        "seam_correspondence": str(SEAM_FILE),
        "mhr_face_mask": str(mask_file),
    },
    "selected_mica_component": int(primary["component_id"]),
    "selected_mica_component_faces": int(primary["face_count"]),
    "mhr_neck_boundary_vertices": int(len(body_loop)),
    "mica_neck_boundary_vertices": int(len(mica_loop_aligned)),
    "bridge_triangle_count": int(len(bridge_faces)),
    "alignment": {
        "mean_sampled_distance_mm": alignment["mean"] * 1000,
        "p95_sampled_distance_mm": alignment["p95"] * 1000,
        "max_sampled_distance_mm": alignment["max"] * 1000,
        "mica_loop_reversed": bool(alignment["reverse"]),
        "cyclic_shift": int(alignment["shift"]),
    },
    "mesh_validation": {
        "combined_vertex_count": int(len(combined_vertices)),
        "combined_face_count": int(len(combined_faces)),
        "degenerate_face_count": degenerate_count,
        "nonmanifold_edge_count": nonmanifold_count,
        "boundary_edge_count": boundary_edge_count,
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "connected_face_components": int(len(mesh.split(only_watertight=False))),
    },
    "preserved_mica_components": preserved_components,
    "rig": {
        "mhr_rig_source_preserved": True,
        "rig_in_exported_glb": False,
        "skin_weights_transferred_to_mica": False,
    },
    "outputs": {
        "glb": str(glb_path),
        "obj": str(obj_path),
        "report": str(report_path),
    },
}

report_path.write_text(json.dumps(report, indent=2))

print("\n========== NECK STITCH REPORT ==========")
print(json.dumps(report, indent=2))
print("\nCreated:")
print(" ", glb_path)
print(" ", obj_path)
print(" ", report_path)

if degenerate_count or nonmanifold_count:
    print("\nWARNING: Geometry validation found issues. Inspect before accepting.")
else:
    print("\nNo degenerate faces or edges with more than two incident faces.")
    print("This is a provisional geometry candidate, not yet a rigged avatar.")

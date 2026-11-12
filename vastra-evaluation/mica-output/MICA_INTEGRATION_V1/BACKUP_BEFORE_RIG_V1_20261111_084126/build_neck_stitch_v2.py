from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
OUT = ROOT / "NECK_STITCH_V2"
OUT.mkdir(parents=True, exist_ok=True)

MHR_FILE = Path("vastra-evaluation/vastra.npz")
MICA_FILE = ROOT / "mica_head_surface_cut_candidate_v2.npz"
SEAM_FILE = ROOT / "ordered_seam_correspondence.npz"
MASK_FILE = Path(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
)

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def fail(message):
    raise RuntimeError(message)

def directed_boundary_loops(faces):
    """Extract boundary loops in the direction of their existing faces."""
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
    boundary = directed[counts[inverse] == 1]

    outgoing, incoming = {}, {}
    for a, b in boundary:
        outgoing.setdefault(int(a), []).append(int(b))
        incoming.setdefault(int(b), []).append(int(a))

    vertices = set(outgoing) | set(incoming)
    bad = [
        v for v in vertices
        if len(outgoing.get(v, [])) != 1
        or len(incoming.get(v, [])) != 1
    ]
    if bad:
        fail(f"Boundary is not a directed collection of loops: {bad[:10]}")

    remaining = set(outgoing)
    loops = []

    while remaining:
        start = min(remaining)
        loop = [start]
        current = start

        while True:
            nxt = outgoing[current][0]
            if nxt == start:
                break
            if nxt in loop:
                fail("Repeated vertex in boundary traversal.")
            loop.append(nxt)
            current = nxt

        loops.append(np.asarray(loop, dtype=np.int64))
        remaining.difference_update(loop)

    return loops

def get_components(faces):
    """Find face-connected components using shared mesh edges."""
    faces = np.asarray(faces, dtype=np.int64)
    n = len(faces)

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    owners = np.tile(np.arange(n), 3)
    edges = np.sort(edges, axis=1)
    _, inverse = np.unique(edges, axis=0, return_inverse=True)

    order = np.argsort(inverse)
    inv = inverse[order]
    own = owners[order]

    starts = np.r_[0, np.flatnonzero(np.diff(inv)) + 1]
    ends = np.r_[starts[1:], len(order)]
    rows, cols = [], []

    for s, e in zip(starts, ends):
        fs = np.unique(own[s:e])
        if len(fs) > 1:
            for f in fs[1:]:
                rows.extend([int(fs[0]), int(f)])
                cols.extend([int(f), int(fs[0])])

    graph = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n, n)
    ).tocsr()

    count, labels = connected_components(
        graph, directed=False, return_labels=True
    )
    return [np.flatnonzero(labels == i) for i in range(count)]

def progression(loop, projected, vertices):
    """
    Rotate a face-directed loop to the point nearest projected[0].
    Test its progression against all ordered projected seam points.
    """
    start = int(np.argmin(
        np.linalg.norm(vertices[loop] - projected[0], axis=1)
    ))
    ordered = np.roll(loop, -start)

    tree = cKDTree(vertices[ordered])
    distances, nearest = tree.query(projected)

    # Circular signed increments; positive means forward progression.
    n = len(ordered)
    delta = np.diff(nearest)
    wrapped = (delta + n / 2) % n - n / 2

    forward = int(np.count_nonzero(wrapped > 0))
    backward = int(np.count_nonzero(wrapped < 0))
    jumps = int(np.count_nonzero(np.abs(wrapped) > 5))

    return {
        "ids": ordered,
        "forward": forward,
        "backward": backward,
        "jumps": jumps,
        "mean": float(distances.mean()),
        "p95": float(np.percentile(distances, 95)),
        "max": float(distances.max())
    }

def directed_edge_set(faces):
    directed = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    boundary = directed[counts[inverse] == 1]
    return {tuple(map(int, e)) for e in boundary}

def make_bridge(body_ids, mica_ids, body_vertices, mica_vertices, offset):
    """
    Both loops follow the same geometric progression.
    Each bridge face reverses the directed edge on the source boundary.
    """
    a = body_ids
    b = mica_ids + offset
    na, nb = len(a), len(b)

    pa = body_vertices[a]
    pb = mica_vertices[mica_ids]

    la = np.linalg.norm(np.roll(pa, -1, axis=0) - pa, axis=1)
    lb = np.linalg.norm(np.roll(pb, -1, axis=0) - pb, axis=1)

    ca = np.r_[0.0, np.cumsum(la)]
    cb = np.r_[0.0, np.cumsum(lb)]
    ca /= max(ca[-1], 1e-12)
    cb /= max(cb[-1], 1e-12)

    i = j = 0
    result = []

    while i < na or j < nb:
        next_a = ca[i + 1] if i < na else float("inf")
        next_b = cb[j + 1] if j < nb else float("inf")

        ai = i % na
        bj = j % nb

        if next_a <= next_b:
            an = (i + 1) % na
            result.append([a[an], a[ai], b[bj]])
            i += 1
        else:
            bn = (j + 1) % nb
            result.append([a[ai], b[bj], b[bn]])
            j += 1

    return np.asarray(result, dtype=np.int64)

def main():
    for p in (MHR_FILE, MICA_FILE, SEAM_FILE, MASK_FILE):
        if not p.exists():
            fail(f"Missing required file: {p}")

    mhr = np.load(MHR_FILE, allow_pickle=True)
    mica = np.load(MICA_FILE, allow_pickle=True)
    seam = np.load(SEAM_FILE, allow_pickle=True)

    body_vertices = np.asarray(mhr["vertices"], dtype=np.float64)
    body_faces_all = np.asarray(mhr["faces"], dtype=np.int64)

    mica_vertices = np.asarray(mica["vertices"], dtype=np.float64) @ R + T
    mica_faces = np.asarray(mica["faces"], dtype=np.int64)

    mask = np.asarray(np.load(MASK_FILE), dtype=bool).reshape(-1)
    if len(mask) != len(body_faces_all):
        fail("MHR face mask length does not match MHR faces.")

    body_faces = body_faces_all[~mask]

    body_ids = np.asarray(
        seam["mhr_boundary_vertex_ids"], dtype=np.int64
    )
    projected = np.asarray(
        seam["mica_projected_points"], dtype=np.float64
    ) @ R + T

    if len(body_ids) != 178 or len(projected) != 178:
        fail("Expected 178 ordered seam correspondences.")

    # Verify MHR seam is exactly a face-directed boundary.
    body_loops = directed_boundary_loops(body_faces)
    matches = [
        loop for loop in body_loops
        if set(loop.tolist()) == set(body_ids.tolist())
    ]
    if len(matches) != 1:
        fail(f"Expected one exact MHR boundary loop; found {len(matches)}.")

    body_directed = directed_edge_set(body_faces)
    for i in range(len(body_ids)):
        edge = (
            int(body_ids[i]),
            int(body_ids[(i + 1) % len(body_ids)])
        )
        if edge not in body_directed:
            fail(f"MHR seam ordering mismatch at edge {edge}.")

    body_loop = body_ids.copy()
    print("MHR boundary: 178/178 directed edges verified.")

    # Evaluate each MICA component independently.
    components = get_components(mica_faces)
    candidates = []

    print("\nMICA component evaluation:")

    for cid, face_ids in enumerate(components):
        component_faces = mica_faces[face_ids]
        loops = directed_boundary_loops(component_faces)
        neck_loops = [x for x in loops if len(x) == 106]

        print(
            f"  Component {cid}: {len(face_ids)} faces; "
            f"boundary loops {[len(x) for x in loops]}"
        )

        if len(neck_loops) != 1:
            continue

        result = progression(
            neck_loops[0], projected, mica_vertices
        )

        print(
            f"    Forward={result['forward']}, "
            f"backward={result['backward']}, "
            f"jumps={result['jumps']}, "
            f"mean={result['mean']*1000:.2f} mm, "
            f"P95={result['p95']*1000:.2f} mm"
        )

        candidates.append({
            "id": cid,
            "face_ids": face_ids,
            "faces": component_faces,
            "loops": loops,
            "progression": result
        })

    # Select only a component whose ORIGINAL face-directed boundary
    # follows the same geometric progression as the ordered MHR seam.
    compatible = [
        c for c in candidates
        if c["progression"]["backward"] >= 100
        and c["progression"]["forward"] <= 10
        and c["progression"]["jumps"] <= 5
    ]

    if not compatible:
        fail(
            "No MICA component has a sufficiently consistent forward "
            "face-directed boundary. No V2 output exported."
        )

    # Prefer the larger compatible surface, then lower seam distance.
    selected = max(
        compatible,
        key=lambda c: (
            len(c["face_ids"]),
            -c["progression"]["mean"]
        )
    )

    cid = selected["id"]
    # Reverse the component's face-directed boundary so it follows
    # the MHR seam progression while retaining opposite source winding.
    mica_loop = selected["progression"]["ids"][::-1].copy()
    prog = progression(
        mica_loop,
        projected,
        mica_vertices
    )
    mica_loop = prog["ids"]
    primary_faces = selected["faces"]

    print(f"\nSELECTED MICA COMPONENT: {cid}")
    print("  Faces:", len(primary_faces))
    print("  Face-directed seam progression verified.")

    # Confirm selected loop follows actual component boundary edges.
    mica_directed = directed_edge_set(primary_faces)
    for i in range(len(mica_loop)):
        edge = (
            int(mica_loop[i]),
            int(mica_loop[(i + 1) % len(mica_loop)])
        )
        if (edge[1], edge[0]) not in mica_directed:
            fail(f"Selected MICA loop does not oppose source face direction at {edge}.")

    # Generate zipper bridge.
    body_count = len(body_vertices)
    combined_vertices = np.vstack([body_vertices, mica_vertices])

    bridge_faces = make_bridge(
        body_loop,
        mica_loop,
        body_vertices,
        mica_vertices,
        body_count
    )

    combined_faces = np.vstack([
        body_faces,
        primary_faces + body_count,
        bridge_faces
    ])

    # Check bridge edge directions against both original boundaries.
    bridge_directed = set(
        map(tuple, bridge_faces[:, [0, 1]].tolist())
    )
    for tri in bridge_faces:
        bridge_directed.add((int(tri[1]), int(tri[2])))
        bridge_directed.add((int(tri[2]), int(tri[0])))

    body_ok = 0
    for i in range(len(body_loop)):
        a = int(body_loop[i])
        b = int(body_loop[(i + 1) % len(body_loop)])
        body_ok += int((b, a) in bridge_directed)

    mica_ok = 0
    for i in range(len(mica_loop)):
        a = int(mica_loop[i]) + body_count
        b = int(mica_loop[(i + 1) % len(mica_loop)]) + body_count
        mica_ok += int((a, b) in bridge_directed)

    print("\nBridge boundary direction checks:")
    print(f"  MHR reversed boundary edges: {body_ok}/178")
    print(f"  MICA reversed boundary edges: {mica_ok}/106")

    if body_ok != 178 or mica_ok != 106:
        fail("Bridge boundary orientation check failed. No export.")

    # Mesh validation.
    mesh = trimesh.Trimesh(
        vertices=combined_vertices,
        faces=combined_faces,
        process=False
    )

    triangles = combined_vertices[combined_faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        ),
        axis=1
    )
    degenerate = int(np.count_nonzero(areas < 1e-12))

    edges = np.vstack([
        combined_faces[:, [0, 1]],
        combined_faces[:, [1, 2]],
        combined_faces[:, [2, 0]]
    ])
    edges = np.sort(edges, axis=1)
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)

    nonmanifold = int(np.count_nonzero(edge_counts > 2))
    boundary_count = int(np.count_nonzero(edge_counts == 1))
    connected = len(mesh.split(only_watertight=False))

    print("\nMesh validation:")
    print("  Vertices:", len(combined_vertices))
    print("  Faces:", len(combined_faces))
    print("  Bridge triangles:", len(bridge_faces))
    print("  Degenerate faces:", degenerate)
    print("  Non-manifold edges:", nonmanifold)
    print("  Boundary edges:", boundary_count)
    print("  Winding consistent:", mesh.is_winding_consistent)
    print("  Watertight:", mesh.is_watertight)
    print("  Connected face components:", connected)

    # Export the main mesh and retain unused MICA parts separately.
    scene = trimesh.Scene()
    scene.add_geometry(
        mesh, geom_name="MHR_BODY_WITH_MICA_HEAD_STITCHED"
    )

    preserved = []
    for other_id, face_ids in enumerate(components):
        if other_id == cid:
            continue

        name = f"MICA_PRESERVED_COMPONENT_{other_id}"
        scene.add_geometry(
            trimesh.Trimesh(
                vertices=mica_vertices,
                faces=mica_faces[face_ids],
                process=False
            ),
            geom_name=name
        )
        preserved.append({
            "component_id": int(other_id),
            "faces": int(len(face_ids)),
            "scene_name": name
        })

    glb = OUT / "vastra_neck_stitched_v2.glb"
    obj = OUT / "vastra_neck_stitched_v2.obj"
    report_file = OUT / "neck_stitch_v2_report.json"

    scene.export(glb)
    mesh.export(obj)

    passed = (
        mesh.is_winding_consistent
        and degenerate == 0
        and nonmanifold == 0
        and connected == 1
        and body_ok == 178
        and mica_ok == 106
    )

    report = {
        "status": (
            "V2_GEOMETRY_VALIDATION_PASSED"
            if passed else "V2_REQUIRES_FURTHER_VALIDATION"
        ),
        "selected_mica_component": int(cid),
        "selected_mica_faces": int(len(primary_faces)),
        "mhr_boundary_vertices": 178,
        "mica_boundary_vertices": 106,
        "bridge_triangles": int(len(bridge_faces)),
        "seam_alignment_mm": {
            "mean": prog["mean"] * 1000,
            "p95": prog["p95"] * 1000,
            "max": prog["max"] * 1000
        },
        "progression": {
            "forward": prog["forward"],
            "backward": prog["backward"],
            "large_jumps": prog["jumps"]
        },
        "bridge_direction_checks": {
            "mhr_reversed_edges": body_ok,
            "mica_reversed_edges": mica_ok
        },
        "mesh_validation": {
            "vertices": int(len(combined_vertices)),
            "faces": int(len(combined_faces)),
            "degenerate_faces": degenerate,
            "nonmanifold_edges": nonmanifold,
            "boundary_edges": boundary_count,
            "winding_consistent": bool(mesh.is_winding_consistent),
            "watertight": bool(mesh.is_watertight),
            "connected_face_components": int(connected)
        },
        "preserved_mica_components": preserved,
        "rig": {
            "mhr_rig_source_preserved": True,
            "rig_in_glb": False,
            "mica_skin_weights_transferred": False
        },
        "outputs": {
            "glb": str(glb),
            "obj": str(obj),
            "report": str(report_file)
        }
    }

    report_file.write_text(json.dumps(report, indent=2))

    print("\n========== NECK STITCH V2 REPORT ==========")
    print(json.dumps(report, indent=2))
    print("\nCreated:")
    print(glb)
    print(obj)
    print(report_file)

    if not passed:
        print("\nWARNING: V2 is not accepted. Do not proceed to rigging.")
    else:
        print("\nV2 topology checks passed. Visual inspection is still required.")

if __name__ == "__main__":
    main()

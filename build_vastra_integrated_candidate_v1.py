from pathlib import Path
import json
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
CUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"

MICA_PATH = ROOT / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
BODY_PATH = CUT / "region_01.ply"

OUT = CUT / "INTEGRATED_AVATAR_V1"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = 240
RINGS = 16
SCALE = 1000.0


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Could not load mesh: {path}")
    return mesh


def clean_loop(points):
    points = np.asarray(points, dtype=float)
    keep = [0]
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[keep[-1]]) > 1e-9:
            keep.append(i)
    points = points[keep]
    if np.linalg.norm(points[0] - points[-1]) < 1e-9:
        points = points[:-1]
    if len(points) < 3:
        raise RuntimeError("Boundary loop has fewer than 3 unique points.")
    return points


def extract_boundary_loop(mesh):
    faces = mesh.faces
    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    edges = np.sort(edges, axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]

    if len(boundary_edges) == 0:
        raise RuntimeError("Body region has no open boundary.")

    adjacency = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    invalid = {v: len(n) for v, n in adjacency.items() if len(n) != 2}
    if invalid:
        raise RuntimeError(
            f"Body boundary is not a simple loop: {len(invalid)} invalid vertices."
        )

    start = min(adjacency)
    loop = [start]
    previous = None
    current = start

    while True:
        neighbours = adjacency[current]
        nxt = neighbours[0] if neighbours[0] != previous else neighbours[1]
        if nxt == start:
            break
        if nxt in loop:
            raise RuntimeError("Repeated vertex in body boundary.")
        loop.append(nxt)
        previous, current = current, nxt
        if len(loop) > len(adjacency):
            raise RuntimeError("Boundary traversal failed.")

    if len(loop) != len(adjacency):
        raise RuntimeError("Body region has multiple boundary loops.")

    return np.asarray(loop, dtype=np.int64)


def resample_loop(points, count):
    points = clean_loop(points)
    closed = np.vstack([points, points[0]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    total = cumulative[-1]

    if total <= 1e-10:
        raise RuntimeError("Boundary perimeter is zero.")

    targets = np.linspace(0, total, count, endpoint=False)
    result = np.zeros((count, 3))

    for i, distance in enumerate(targets):
        segment = np.searchsorted(cumulative, distance, side="right") - 1
        segment = min(segment, len(lengths) - 1)
        t = (distance - cumulative[segment]) / max(lengths[segment], 1e-12)
        result[i] = (
            closed[segment] * (1 - t)
            + closed[segment + 1] * t
        )

    return result


def perimeter(points):
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())


def align_loops(mica, body):
    best = None
    for reverse in (False, True):
        candidate = body[::-1].copy() if reverse else body.copy()
        for shift in range(len(candidate)):
            shifted = np.roll(candidate, shift, axis=0)
            distances = np.linalg.norm(mica - shifted, axis=1)
            score = float(np.mean(distances ** 2))
            if best is None or score < best["score"]:
                best = {
                    "score": score,
                    "reverse": reverse,
                    "shift": shift,
                    "points": shifted.copy(),
                    "distances": distances.copy()
                }
    return best


def build_bridge(start, end, ring_count):
    n = len(start)
    rings = []

    for k in range(ring_count + 1):
        t = k / ring_count

        # Smoothstep controls ring progression. Endpoints remain exact.
        s = t * t * (3.0 - 2.0 * t)
        ring = (1.0 - s) * start + s * end
        rings.append(ring)

    vertices = np.vstack(rings)
    faces = []

    for k in range(ring_count):
        lower = k * n
        upper = (k + 1) * n

        for i in range(n):
            j = (i + 1) % n
            a, b = lower + i, lower + j
            c, d = upper + j, upper + i
            faces.extend([[a, b, c], [a, c, d]])

    return vertices, np.asarray(faces, dtype=np.int64)


def main():
    for path in [MICA_PATH, BOUNDARY_PATH, BODY_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    mica = load_mesh(MICA_PATH)
    body = load_mesh(BODY_PATH)

    mica_ids = np.asarray(np.load(BOUNDARY_PATH), dtype=np.int64).reshape(-1)
    if mica_ids.min() < 0 or mica_ids.max() >= len(mica.vertices):
        raise RuntimeError("MICA boundary indices do not match the MICA mesh.")

    mica_loop = clean_loop(mica.vertices[mica_ids])
    body_ids = extract_boundary_loop(body)
    body_loop = clean_loop(body.vertices[body_ids])

    mica_samples = resample_loop(mica_loop, SAMPLES)
    body_samples = resample_loop(body_loop, SAMPLES)

    alignment = align_loops(mica_samples, body_samples)
    aligned_body = alignment["points"]
    gaps = alignment["distances"]

    bridge_vertices, bridge_faces = build_bridge(
        mica_samples, aligned_body, RINGS
    )

    bridge = trimesh.Trimesh(
        vertices=bridge_vertices,
        faces=bridge_faces,
        process=False
    )

    # Export independent assets and a combined scene.
    bridge.export(OUT / "neck_transition_candidate_v1.obj")

    mica_copy = mica.copy()
    body_copy = body.copy()

    # Distinct colors for visual inspection.
    mica_copy.visual.vertex_colors = np.tile(
        [50, 175, 255, 255], (len(mica_copy.vertices), 1)
    )
    body_copy.visual.vertex_colors = np.tile(
        [145, 165, 180, 255], (len(body_copy.vertices), 1)
    )
    bridge.visual.vertex_colors = np.tile(
        [255, 65, 170, 255], (len(bridge.vertices), 1)
    )

    scene = trimesh.Scene()
    scene.add_geometry(mica_copy, node_name="MICA_HEAD")
    scene.add_geometry(body_copy, node_name="MHR_BODY_REGION")
    scene.add_geometry(bridge, node_name="NECK_TRANSITION_CANDIDATE")

    glb_path = OUT / "vastra_integrated_avatar_candidate_v1.glb"
    scene.export(glb_path)

    # Single OBJ file with separate, unwelded components.
    combined = trimesh.util.concatenate([
        mica_copy,
        body_copy,
        bridge
    ])
    combined.export(OUT / "vastra_integrated_components_v1.obj")

    report = {
        "status": "INTEGRATED_GEOMETRY_CANDIDATE_NOT_PRODUCTION_APPROVED",
        "units": {
            "source": "metres",
            "report": "millimetres"
        },
        "components": {
            "mica_vertices": int(len(mica.vertices)),
            "mica_faces": int(len(mica.faces)),
            "body_vertices": int(len(body.vertices)),
            "body_faces": int(len(body.faces)),
            "bridge_vertices": int(len(bridge.vertices)),
            "bridge_faces": int(len(bridge.faces))
        },
        "boundaries": {
            "mica_original_vertices": int(len(mica_loop)),
            "body_original_vertices": int(len(body_loop)),
            "sample_count": SAMPLES,
            "mica_perimeter_mm": perimeter(mica_loop) * SCALE,
            "body_perimeter_mm": perimeter(body_loop) * SCALE,
            "body_reversed": bool(alignment["reverse"]),
            "cyclic_shift": int(alignment["shift"]),
            "mean_gap_mm": float(np.mean(gaps) * SCALE),
            "median_gap_mm": float(np.median(gaps) * SCALE),
            "p95_gap_mm": float(np.percentile(gaps, 95) * SCALE),
            "maximum_gap_mm": float(np.max(gaps) * SCALE)
        },
        "bridge": {
            "ring_count": RINGS + 1,
            "triangle_count": int(len(bridge.faces)),
            "watertight_standalone": bool(bridge.is_watertight),
            "winding_consistent": bool(bridge.is_winding_consistent)
        },
        "integration_validation": {
            "components_welded": False,
            "single_manifold_surface": False,
            "self_intersection_tested": False,
            "127_joint_skinning_transferred": False,
            "source_meshes_modified": False,
            "skeleton_modified": False
        },
        "outputs": {
            "glb": str(glb_path),
            "obj": str(OUT / "vastra_integrated_components_v1.obj"),
            "bridge": str(OUT / "neck_transition_candidate_v1.obj")
        }
    }

    (OUT / "vastra_integration_report_v1.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n========== VASTRA INTEGRATED CANDIDATE V1 ==========")
    print("MICA boundary vertices:", len(mica_loop))
    print("MHR body boundary vertices:", len(body_loop))
    print("MICA perimeter: %.3f mm" % (perimeter(mica_loop) * SCALE))
    print("MHR body perimeter: %.3f mm" % (perimeter(body_loop) * SCALE))
    print("Mean gap: %.3f mm" % (np.mean(gaps) * SCALE))
    print("P95 gap: %.3f mm" % (np.percentile(gaps, 95) * SCALE))
    print("Maximum gap: %.3f mm" % (np.max(gaps) * SCALE))
    print("Bridge vertices:", len(bridge.vertices))
    print("Bridge faces:", len(bridge.faces))
    print("\nGLB:", glb_path)
    print("Report:", OUT / "vastra_integration_report_v1.json")
    print("\nSource meshes and skeleton remain unchanged.")
    print("This candidate is not yet welded or rigged.")


if __name__ == "__main__":
    main()

import csv
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4_DIR = ROOT / "CONSTRAINED_SURFACE_PATHS_V4"
OPT_DIR = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
OUT = ROOT / "MICA_MHR_TANGENT_ROUTES_V2"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
CORRIDOR_MM = 10.0
TANGENT_PENALTY_MM = 12.0
TRIANGLE_CANDIDATES = 128

data = np.load(V4_DIR / "surface_paths_v4.npz")
vertices = np.asarray(data["refined_vertices"], dtype=np.float64)
faces = np.asarray(data["refined_faces"], dtype=np.int64)
route = np.asarray(data["route_points"], dtype=np.float64)

targets = np.asarray(
    np.load(OPT_DIR / "optimized_30_targets.npy"),
    dtype=np.float64,
)
positions = np.asarray(
    np.load(OPT_DIR / "optimized_route_positions_mm.npy"),
    dtype=np.float64,
) / MM

if targets.shape != (30, 3) or positions.shape != (30,):
    raise ValueError("Expected exactly 30 targets and route positions.")

# Original V4 route arc-length parameterization.
route_edges = np.linalg.norm(np.roll(route, -1, axis=0) - route, axis=1)
route_cumulative = np.concatenate([[0.0], np.cumsum(route_edges)])
route_length = float(route_cumulative[-1])

def route_point_at(s):
    s = s % route_length
    idx = int(np.searchsorted(route_cumulative, s, side="right") - 1)
    idx = min(idx, len(route) - 1)
    t = (s - route_cumulative[idx]) / max(route_edges[idx], 1e-12)
    return route[idx] * (1 - t) + route[(idx + 1) % len(route)] * t

# Forward tangent on V4 at each target.
def route_tangent(s):
    delta = 0.005  # 5 mm either side
    before = route_point_at(s - delta)
    after = route_point_at(s + delta)
    tangent = after - before
    norm = np.linalg.norm(tangent)
    if norm < 1e-12:
        raise ValueError("Cannot determine V4 tangent at target.")
    return tangent / norm

tangents = np.asarray([route_tangent(s) for s in positions])

# Build unique mesh-edge graph.
print("Building refined MHR graph...")
mesh_edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
])
mesh_edges.sort(axis=1)
mesh_edges = np.unique(mesh_edges, axis=0)

edge_lengths = np.linalg.norm(
    vertices[mesh_edges[:, 0]] - vertices[mesh_edges[:, 1]], axis=1
)

n_vertices = len(vertices)
rr = np.concatenate([mesh_edges[:, 0], mesh_edges[:, 1]])
cc = np.concatenate([mesh_edges[:, 1], mesh_edges[:, 0]])
ww = np.concatenate([edge_lengths, edge_lengths])

full_graph = sp.csr_matrix(
    (ww, (rr, cc)),
    shape=(n_vertices, n_vertices),
)

# Find containing target triangles using nearest centroid shortlist.
triangles = vertices[faces]
centroids = triangles.mean(axis=1)
centroid_tree = cKDTree(centroids)

def locate_target(point):
    k = min(TRIANGLE_CANDIDATES, len(faces))
    _, ids = centroid_tree.query(point, k=k)
    ids = np.atleast_1d(ids)
    closest = trimesh.triangles.closest_point(
        triangles[ids],
        np.repeat(point[None, :], len(ids), axis=0),
    )
    distances = np.linalg.norm(closest - point[None, :], axis=1)
    best = int(np.argmin(distances))
    return int(ids[best]), float(distances[best])

target_faces = []
projection_errors = []
for p in targets:
    fid, error = locate_target(p)
    target_faces.append(fid)
    projection_errors.append(error)

target_faces = np.asarray(target_faces)
projection_errors = np.asarray(projection_errors)

# Densified V4 route intervals define the permitted corridor.
def interval_polyline(s0, s1):
    if s1 <= s0:
        s1 += route_length
    internal = []
    for cycle in (0, 1, 2):
        shifted = route_cumulative[:-1] + cycle * route_length
        internal.extend(
            float(x) for x in shifted if s0 < x < s1
        )
    values = [s0] + sorted(set(internal)) + [s1]
    return np.asarray([route_point_at(x) for x in values])

def densify(points, spacing):
    out = []
    for a, b in zip(points[:-1], points[1:]):
        length = np.linalg.norm(b - a)
        n = max(1, int(np.ceil(length / spacing)))
        for k in range(n):
            t = k / n
            out.append(a * (1 - t) + b * t)
    out.append(points[-1])
    return np.asarray(out)

def make_directed_corridor_graph(allowed, start_face, end_face,
                                 start, end, tangent_start, tangent_end):
    start_ids = faces[start_face]
    end_ids = faces[end_face]
    allowed[start_ids] = True
    allowed[end_ids] = True

    mask = allowed[mesh_edges[:, 0]] & allowed[mesh_edges[:, 1]]
    selected = mesh_edges[mask]
    selected_lengths = edge_lengths[mask]

    source = n_vertices
    destination = n_vertices + 1

    # Interior mesh edges remain bidirectional.
    rows = [selected[:, 0], selected[:, 1]]
    cols = [selected[:, 1], selected[:, 0]]
    weights = [selected_lengths, selected_lengths]

    # Source connector costs include alignment with the forward V4 tangent.
    for vid in start_ids:
        direction = vertices[vid] - start
        length = np.linalg.norm(direction)
        if length < 1e-12:
            direction_cost = 0.0
        else:
            alignment = np.dot(direction / length, tangent_start)
            direction_cost = (TANGENT_PENALTY_MM / MM) * (1 - alignment)
        rows.append(np.array([source]))
        cols.append(np.array([vid]))
        weights.append(np.array([length + direction_cost]))

    # Destination connector costs also follow the forward V4 tangent.
    for vid in end_ids:
        direction = end - vertices[vid]
        length = np.linalg.norm(direction)
        if length < 1e-12:
            direction_cost = 0.0
        else:
            alignment = np.dot(direction / length, tangent_end)
            direction_cost = (TANGENT_PENALTY_MM / MM) * (1 - alignment)
        rows.append(np.array([vid]))
        cols.append(np.array([destination]))
        weights.append(np.array([length + direction_cost]))

    graph = sp.csr_matrix(
        (np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_vertices + 2, n_vertices + 2),
    )
    return graph, source, destination

def recover_path(predecessors, source, destination):
    result = [destination]
    current = destination
    while current != source:
        current = int(predecessors[current])
        if current < 0:
            return None
        result.append(current)
        if len(result) > n_vertices + 2:
            raise RuntimeError("Predecessor cycle detected.")
    result.reverse()
    return result

paths = []
rows_out = []

print("\nOptimizing 30 tangent-coordinated segments...")

for i in range(30):
    j = (i + 1) % 30
    s0 = float(positions[i])
    s1 = float(positions[j])
    if j == 0:
        s1 += route_length

    original = interval_polyline(s0, s1)
    samples = densify(original, 0.001)
    tree = cKDTree(samples)
    distances, _ = tree.query(vertices, k=1)
    allowed = distances <= CORRIDOR_MM / MM

    start = targets[i]
    end = targets[j]

    graph, source, destination = make_directed_corridor_graph(
        allowed,
        int(target_faces[i]),
        int(target_faces[j]),
        start,
        end,
        tangents[i],
        tangents[j],
    )

    dist, pred = dijkstra(
        graph,
        directed=True,
        indices=source,
        return_predecessors=True,
    )

    if not np.isfinite(dist[destination]):
        raise RuntimeError(
            f"No tangent-coordinated path for segment {i} "
            f"inside {CORRIDOR_MM} mm corridor."
        )

    ids = recover_path(pred, source, destination)
    interior = [x for x in ids if x < n_vertices]
    path = np.vstack([
        start,
        vertices[np.asarray(interior, dtype=np.int64)],
        end,
    ])

    if len(path) > 1:
        keep = np.concatenate([
            [True],
            np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-10
        ])
        path = path[keep]

    actual_length_mm = float(
        np.linalg.norm(np.diff(path, axis=0), axis=1).sum() * MM
    )
    chord_mm = float(np.linalg.norm(end - start) * MM)
    original_length_mm = float((s1 - s0) * MM)

    paths.append(path)
    rows_out.append({
        "segment": i,
        "next_segment": j,
        "original_v4_length_mm": original_length_mm,
        "new_path_length_mm": actual_length_mm,
        "target_chord_mm": chord_mm,
        "new_path_over_chord": actual_length_mm / max(chord_mm, 1e-9),
        "path_point_count": len(path),
    })

    print(
        f"{i:02d}: V4={original_length_mm:.2f} mm | "
        f"new={actual_length_mm:.2f} mm | "
        f"chord={chord_mm:.2f} mm"
    )

# Join all 30 segments, retaining shared endpoints once.
combined = []
for path in paths:
    if combined:
        combined.extend(path[1:])
    else:
        combined.extend(path)
combined = np.asarray(combined)

new_total_mm = float(
    np.linalg.norm(np.diff(combined, axis=0), axis=1).sum() * MM
)
old_total_mm = float(sum(r["original_v4_length_mm"] for r in rows_out))
chord_total_mm = float(sum(r["target_chord_mm"] for r in rows_out))

with (OUT / "segment_route_comparison_v2.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    writer.writeheader()
    writer.writerows(rows_out)

np.save(OUT / "tangent_coordinated_route_points_v2.npy", combined)
np.save(OUT / "tangent_reference_directions_v2.npy", tangents)

report = {
    "method": "V4 tangent-coordinated corridor routing",
    "corridor_width_mm": CORRIDOR_MM,
    "tangent_penalty_mm": TANGENT_PENALTY_MM,
    "target_count": 30,
    "target_projection_mean_mm": float(projection_errors.mean() * MM),
    "target_projection_max_mm": float(projection_errors.max() * MM),
    "original_v4_length_mm": old_total_mm,
    "new_candidate_length_mm": new_total_mm,
    "target_chord_perimeter_mm": chord_total_mm,
    "length_reduction_from_v4_mm": old_total_mm - new_total_mm,
    "length_reduction_from_v4_percent": (
        100 * (old_total_mm - new_total_mm) / old_total_mm
    ),
    "new_candidate_over_mica_perimeter": new_total_mm / 678.0687824387876,
    "limitations": [
        "Endpoint tangent references come from original V4.",
        "This is a tangent-guided graph optimization, not a global continuous geodesic solver.",
        "A separate validation is required for surface adherence, smoothness, and self-intersection.",
        "Anatomical seam validity is not established.",
        "No source mesh or skeleton was modified.",
    ],
}

(OUT / "tangent_route_report_v2.json").write_text(
    json.dumps(report, indent=2)
)

print("\nV2 FINAL ROUTE COMPARISON")
print(json.dumps({
    "original_v4_mm": old_total_mm,
    "new_candidate_mm": new_total_mm,
    "target_chords_mm": chord_total_mm,
    "reduction_mm": old_total_mm - new_total_mm,
    "reduction_percent": report["length_reduction_from_v4_percent"],
    "candidate_over_mica_perimeter": report["new_candidate_over_mica_perimeter"],
    "candidate_points": len(combined),
}, indent=2))

print("\nSaved:", OUT)

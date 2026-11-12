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
OUT = ROOT / "MICA_MHR_SHORTER_ROUTES_V1"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
CORRIDOR_RADII_MM = [10, 15, 20, 30, 40, 50]
ROUTE_SAMPLE_MM = 1.0
TRIANGLE_CANDIDATES = 128


def load_required(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return path


data = np.load(load_required(V4_DIR / "surface_paths_v4.npz"))
vertices = np.asarray(data["refined_vertices"], dtype=np.float64)
faces = np.asarray(data["refined_faces"], dtype=np.int64)
route = np.asarray(data["route_points"], dtype=np.float64)

targets = np.asarray(
    np.load(load_required(OPT_DIR / "optimized_30_targets.npy")),
    dtype=np.float64,
)
positions = np.asarray(
    np.load(load_required(OPT_DIR / "optimized_route_positions_mm.npy")),
    dtype=np.float64,
).reshape(-1) / MM

if vertices.shape[1] != 3 or faces.shape[1] != 3:
    raise ValueError("Unexpected mesh dimensions.")
if targets.shape != (30, 3) or positions.shape != (30,):
    raise ValueError("Expected 30 optimized targets and route positions.")

# All coordinates and route positions are now in metres.
edge_lengths = np.linalg.norm(np.roll(route, -1, axis=0) - route, axis=1)
route_cumulative = np.concatenate([[0.0], np.cumsum(edge_lengths)])
route_length = float(route_cumulative[-1])

if positions[0] < -1e-8 or positions[-1] > route_length + 1e-5:
    raise ValueError("Optimized positions do not fit the V4 route.")

print("Building MHR surface graph...")
mesh_edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
])
mesh_edges.sort(axis=1)
mesh_edges = np.unique(mesh_edges, axis=0)

edge_weights = np.linalg.norm(
    vertices[mesh_edges[:, 0]] - vertices[mesh_edges[:, 1]], axis=1
)

n_vertices = len(vertices)
rows = np.concatenate([mesh_edges[:, 0], mesh_edges[:, 1]])
cols = np.concatenate([mesh_edges[:, 1], mesh_edges[:, 0]])
weights = np.concatenate([edge_weights, edge_weights])

full_graph = sp.csr_matrix(
    (weights, (rows, cols)),
    shape=(n_vertices, n_vertices),
)

# Locate each target on the refined mesh using exact closest-point
# calculations on its nearest triangle-centroid candidates.
triangles = vertices[faces]
centroids = triangles.mean(axis=1)
centroid_tree = cKDTree(centroids)


def locate_target(point):
    k = min(TRIANGLE_CANDIDATES, len(faces))
    _, candidate_ids = centroid_tree.query(point, k=k)
    candidate_ids = np.atleast_1d(candidate_ids)

    candidate_triangles = triangles[candidate_ids]
    repeated_points = np.repeat(point[None, :], len(candidate_ids), axis=0)

    closest = trimesh.triangles.closest_point(
        candidate_triangles, repeated_points
    )
    distances = np.linalg.norm(closest - point[None, :], axis=1)

    best = int(np.argmin(distances))
    face_id = int(candidate_ids[best])
    return face_id, closest[best], float(distances[best])


target_faces = []
target_projection_errors = []

for point in targets:
    face_id, projected, error = locate_target(point)
    target_faces.append(face_id)
    target_projection_errors.append(error)

target_faces = np.asarray(target_faces, dtype=np.int64)
target_projection_errors = np.asarray(target_projection_errors)

print(
    "Target projection errors (mm):",
    "mean=", float(target_projection_errors.mean() * MM),
    "max=", float(target_projection_errors.max() * MM),
)

# Interpolate a point on the closed V4 route at a given arc position.
def route_point_at(s):
    s = s % route_length
    idx = int(np.searchsorted(route_cumulative, s, side="right") - 1)
    idx = min(idx, len(route) - 1)
    local = (s - route_cumulative[idx]) / max(edge_lengths[idx], 1e-12)
    return route[idx] * (1.0 - local) + route[(idx + 1) % len(route)] * local


# Return the original V4 interval between two cyclic target positions.
def interval_polyline(start_s, end_s):
    if end_s <= start_s:
        end_s += route_length

    internal = []
    for cycle in (0, 1, 2):
        shifted = route_cumulative[:-1] + cycle * route_length
        internal.extend(
            float(x) for x in shifted
            if start_s + 1e-9 < x < end_s - 1e-9
        )

    arc_positions = [start_s] + sorted(set(internal)) + [end_s]
    return np.asarray([route_point_at(x) for x in arc_positions])


def densify_polyline(points, max_spacing):
    samples = []
    for a, b in zip(points[:-1], points[1:]):
        length = float(np.linalg.norm(b - a))
        count = max(1, int(np.ceil(length / max_spacing)))
        for j in range(count):
            t = j / count
            samples.append(a * (1 - t) + b * t)
    samples.append(points[-1])
    return np.asarray(samples)


def build_corridor_graph(allowed, start_face, end_face, start, end):
    # Include the endpoint triangle vertices so the virtual endpoint
    # can connect to its containing triangle even at corridor boundaries.
    start_ids = faces[start_face]
    end_ids = faces[end_face]
    allowed[start_ids] = True
    allowed[end_ids] = True

    edge_mask = allowed[mesh_edges[:, 0]] & allowed[mesh_edges[:, 1]]
    selected = mesh_edges[edge_mask]
    selected_weights = edge_weights[edge_mask]

    src_node = n_vertices
    dst_node = n_vertices + 1

    rr = [selected[:, 0], selected[:, 1]]
    cc = [selected[:, 1], selected[:, 0]]
    ww = [selected_weights, selected_weights]

    # Connect virtual target nodes to vertices of their containing triangles.
    start_connect = np.linalg.norm(vertices[start_ids] - start, axis=1)
    end_connect = np.linalg.norm(vertices[end_ids] - end, axis=1)

    rr.extend([
        np.full(3, src_node, dtype=np.int64),
        start_ids,
        end_ids,
        np.full(3, dst_node, dtype=np.int64),
    ])
    cc.extend([start_ids, np.full(3, src_node, dtype=np.int64),
               np.full(3, dst_node, dtype=np.int64), end_ids])
    ww.extend([start_connect, start_connect, end_connect, end_connect])

    graph = sp.csr_matrix(
        (
            np.concatenate(ww),
            (np.concatenate(rr), np.concatenate(cc)),
        ),
        shape=(n_vertices + 2, n_vertices + 2),
    )
    return graph, src_node, dst_node


def recover_path(predecessors, source, destination):
    path = [destination]
    current = destination

    while current != source:
        current = int(predecessors[current])
        if current < 0:
            return None
        path.append(current)
        if len(path) > n_vertices + 2:
            raise RuntimeError("Path reconstruction cycle detected.")

    path.reverse()
    return path


results = []
all_segment_paths = []
chosen_radii = []

print("\nOptimizing 30 route segments...")

for i in range(30):
    j = (i + 1) % 30

    start = targets[i]
    end = targets[j]

    s0 = float(positions[i])
    s1 = float(positions[j])
    if j == 0:
        s1 += route_length

    original_interval = interval_polyline(s0, s1)
    corridor_samples = densify_polyline(
        original_interval, ROUTE_SAMPLE_MM / MM
    )
    corridor_tree = cKDTree(corridor_samples)

    # Approximate vertex-to-original-route distance using a 1 mm
    # densified route. This defines the permitted search corridor.
    distances, _ = corridor_tree.query(vertices, k=1)

    start_face = int(target_faces[i])
    end_face = int(target_faces[j])

    best = None
    for radius_mm in CORRIDOR_RADII_MM:
        allowed = distances <= radius_mm / MM

        graph, source, destination = build_corridor_graph(
            allowed, start_face, end_face, start, end
        )

        dist, pred = dijkstra(
            graph,
            directed=False,
            indices=source,
            return_predecessors=True,
        )

        if not np.isfinite(dist[destination]):
            continue

        path_ids = recover_path(pred, source, destination)
        if path_ids is None:
            continue

        # Remove virtual nodes; retain the exact target endpoints.
        interior = [
            x for x in path_ids
            if x < n_vertices
        ]
        path_points = np.vstack([
            start,
            vertices[np.asarray(interior, dtype=np.int64)],
            end,
        ])

        # Remove consecutive duplicate points.
        if len(path_points) > 1:
            keep = np.concatenate([
                [True],
                np.linalg.norm(np.diff(path_points, axis=0), axis=1) > 1e-10
            ])
            path_points = path_points[keep]

        length = float(
            np.linalg.norm(np.diff(path_points, axis=0), axis=1).sum()
        )

        best = {
            "radius_mm": radius_mm,
            "path_points": path_points,
            "length_m": length,
        }
        break

    if best is None:
        raise RuntimeError(
            f"No corridor path found for segment {i} even at "
            f"{CORRIDOR_RADII_MM[-1]} mm. Do not widen automatically."
        )

    source_edge_mm = float(
        np.linalg.norm(targets[j] - targets[i]) * MM
    )
    original_arc_mm = float((s1 - s0) * MM)
    new_arc_mm = best["length_m"] * MM

    row = {
        "segment": i,
        "next_segment": j,
        "corridor_radius_mm": best["radius_mm"],
        "target_chord_mm": source_edge_mm,
        "original_v4_arc_mm": original_arc_mm,
        "new_surface_arc_mm": new_arc_mm,
        "new_arc_over_chord": new_arc_mm / max(source_edge_mm, 1e-9),
        "new_arc_over_original_v4": new_arc_mm / max(original_arc_mm, 1e-9),
        "path_point_count": len(best["path_points"]),
    }

    results.append(row)
    all_segment_paths.append(best["path_points"])
    chosen_radii.append(best["radius_mm"])

    print(
        f"Segment {i:02d}: "
        f"V4={original_arc_mm:.2f} mm | "
        f"new={new_arc_mm:.2f} mm | "
        f"chord={source_edge_mm:.2f} mm | "
        f"corridor={best['radius_mm']} mm"
    )

# Concatenate segment paths without duplicating shared target endpoints.
combined = []
for path in all_segment_paths:
    if combined:
        combined.extend(path[1:])
    else:
        combined.extend(path)

combined = np.asarray(combined, dtype=np.float64)
new_total_mm = float(
    np.linalg.norm(np.diff(combined, axis=0), axis=1).sum()
)
old_total_mm = route_length * MM
chord_total_mm = float(
    sum(r["target_chord_mm"] for r in results)
)
source_perimeter_mm = 678.0687824387876

with (OUT / "segment_route_comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

np.save(OUT / "shorter_route_candidate_points.npy", combined)
np.save(OUT / "shorter_route_target_projection_errors_mm.npy",
        target_projection_errors * MM)

report = {
    "candidate": "MHR constrained corridor shortest paths V1",
    "mesh_vertices": int(n_vertices),
    "mesh_faces": int(len(faces)),
    "target_count": 30,
    "target_projection_error_mean_mm": float(
        target_projection_errors.mean() * MM
    ),
    "target_projection_error_max_mm": float(
        target_projection_errors.max() * MM
    ),
    "original_v4_length_mm": old_total_mm,
    "target_chord_perimeter_mm": chord_total_mm,
    "new_candidate_length_mm": new_total_mm,
    "source_mica_perimeter_mm": source_perimeter_mm,
    "new_candidate_over_mica_ratio": (
        new_total_mm / source_perimeter_mm
    ),
    "reduction_from_v4_mm": old_total_mm - new_total_mm,
    "reduction_from_v4_percent": (
        100.0 * (old_total_mm - new_total_mm) / old_total_mm
    ),
    "candidate_over_chord_ratio": (
        new_total_mm / max(chord_total_mm, 1e-9)
    ),
    "segment_count": len(results),
    "corridor_radii_used_mm": chosen_radii,
    "segments": results,
    "limitations": [
        "This is a geometric corridor-constrained path candidate, not proof of an anatomical seam.",
        "The corridor uses distance to a 1 mm sampled V4 polyline.",
        "Independent segment paths share target endpoints but have not been checked for smooth tangent continuity.",
        "Self-intersection and anatomical plausibility still require separate validation.",
        "No mesh deformation, cutting, welding, or skeleton modification was performed."
    ],
}

(OUT / "shorter_route_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nFINAL ROUTE COMPARISON")
print(json.dumps({
    "original_v4_mm": old_total_mm,
    "target_chords_mm": chord_total_mm,
    "new_candidate_mm": new_total_mm,
    "mica_perimeter_mm": source_perimeter_mm,
    "reduction_mm": old_total_mm - new_total_mm,
    "reduction_percent": report["reduction_from_v4_percent"],
    "new_candidate_over_mica": report["new_candidate_over_mica_ratio"],
    "candidate_over_chord": report["candidate_over_chord_ratio"],
}, indent=2))

print("\nSaved:")
print(OUT / "segment_route_comparison.csv")
print(OUT / "shorter_route_candidate_points.npy")
print(OUT / "shorter_route_report.json")

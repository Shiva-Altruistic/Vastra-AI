import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/person4_alignment/GEODESIC_SEAM_V1"
OUT.mkdir(parents=True, exist_ok=True)

# Person 4 source geometry and existing MICA boundary.
data = np.load(ROOT / "vastra.npz")
V = np.asarray(data["original_vertices"], dtype=np.float64)
F = np.asarray(data["faces"], dtype=np.int64)

boundary_data = np.load(
    ROOT / "mica-output/person4_alignment/fresh_mica_boundary_component_1.npy"
)

if boundary_data.ndim == 1:
    # The file contains MICA vertex indices, not XYZ coordinates.
    mica_vertices = np.load(
        ROOT / "mica-output/person4_alignment/mica_head_person4_fresh_aligned_vertices.npy"
    ).astype(np.float64)

    boundary_indices = boundary_data.astype(np.int64)

    if boundary_indices.min() < 0 or boundary_indices.max() >= len(mica_vertices):
        raise ValueError("MICA boundary contains invalid vertex indices.")

    boundary = mica_vertices[boundary_indices]

elif boundary_data.ndim == 2 and boundary_data.shape[1] == 3:
    boundary = boundary_data.astype(np.float64)

else:
    raise ValueError(
        f"Unsupported MICA boundary shape: {boundary_data.shape}"
    )

print("MICA boundary input shape:", boundary_data.shape)
print("Resolved MICA boundary coordinates:", boundary.shape)

# One projected MHR triangle ID for each of the 30 ordered MICA boundary points.
triangle_ids = np.array([
    11442, 11446, 11450, 11452, 11623, 11622, 11738, 11741, 11743, 11745,
    11630, 11632, 11634, 11637, 11542, 11472, 11474, 11556, 11658, 11943,
    12121, 11952, 11796, 11567, 11486, 11425, 11427, 11431, 11434, 11438
], dtype=np.int64)

if len(boundary) != len(triangle_ids):
    raise ValueError(
        f"Boundary count {len(boundary)} != triangle anchor count {len(triangle_ids)}"
    )
if F.ndim != 2 or F.shape[1] != 3:
    raise ValueError(f"Unexpected face array shape: {F.shape}")
if triangle_ids.max() >= len(F):
    raise ValueError("A projected triangle ID is outside the MHR face array.")

# Build the undirected graph from actual MHR mesh edges.
edges = np.vstack((F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]))
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

edge_lengths = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
valid = edge_lengths > 1e-10
edges = edges[valid]
edge_lengths = edge_lengths[valid]

# Map each projected point to the closest vertex of its selected MHR triangle.
anchors = []
anchor_distances = []
for point, face_id in zip(boundary, triangle_ids):
    tri_vertices = F[face_id]
    distances = np.linalg.norm(V[tri_vertices] - point, axis=1)
    k = int(np.argmin(distances))
    anchors.append(int(tri_vertices[k]))
    anchor_distances.append(float(distances[k]))
anchors = np.asarray(anchors, dtype=np.int64)

if len(np.unique(anchors)) < 10:
    raise RuntimeError("Too many repeated anchor vertices; refusing to build a path.")

# Distance from every MHR vertex to each corresponding MICA boundary segment.
def point_segment_distances(points, a, b):
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-15:
        return np.linalg.norm(points - a, axis=1)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0)
    closest = a[None, :] + t[:, None] * ab[None, :]
    return np.linalg.norm(points - closest, axis=1)

# The penalty encourages paths to remain near the intended MICA boundary.
# It does not force the path onto the boundary or guarantee anatomical validity.
DISTANCE_PENALTY = 3.0
DISTANCE_SCALE = 0.020  # 20 mm

path_indices = []
segment_reports = []

for i in range(len(anchors)):
    j = (i + 1) % len(anchors)
    source = int(anchors[i])
    target = int(anchors[j])

    distances_to_target_segment = point_segment_distances(
        V, boundary[i], boundary[j]
    )

    edge_deviation = (
        distances_to_target_segment[edges[:, 0]]
        + distances_to_target_segment[edges[:, 1]]
    ) * 0.5

    weights = edge_lengths * (
        1.0 + DISTANCE_PENALTY * edge_deviation / DISTANCE_SCALE
    )

    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    vals = np.concatenate((weights, weights))
    graph = coo_matrix((vals, (rows, cols)), shape=(len(V), len(V))).tocsr()

    distances, predecessors = dijkstra(
        graph, directed=False, indices=source, return_predecessors=True
    )

    if not np.isfinite(distances[target]):
        raise RuntimeError(f"No connected MHR surface path for segment {i} -> {j}")

    segment = [target]
    current = target
    while current != source:
        current = int(predecessors[current])
        if current < 0:
            raise RuntimeError(f"Path reconstruction failed for segment {i} -> {j}")
        segment.append(current)
        if len(segment) > len(V):
            raise RuntimeError("Path reconstruction exceeded mesh vertex count.")

    segment.reverse()
    if path_indices:
        segment = segment[1:]
    path_indices.extend(segment)

    segment_points = V[np.asarray(segment, dtype=np.int64)]
    geometric_length = float(
        np.linalg.norm(np.diff(segment_points, axis=0), axis=1).sum()
    )

    segment_reports.append({
        "boundary_segment": [int(i), int(j)],
        "start_vertex": source,
        "end_vertex": target,
        "path_vertex_count": len(segment),
        "surface_path_length_mm": geometric_length * 1000.0,
        "weighted_graph_cost": float(distances[target]),
        "target_boundary_segment_length_mm":
            float(np.linalg.norm(boundary[j] - boundary[i]) * 1000.0)
    })

# Remove consecutive duplicates and close the path.
clean_path = []
for idx in path_indices:
    if not clean_path or idx != clean_path[-1]:
        clean_path.append(idx)
if clean_path[-1] != clean_path[0]:
    clean_path.append(clean_path[0])

path_indices = np.asarray(clean_path, dtype=np.int64)
path_points = V[path_indices]

# Calculate distances from path vertices to the MICA boundary polyline.
all_boundary_segments = list(zip(boundary, np.roll(boundary, -1, axis=0)))
path_boundary_distances = np.full(len(path_points), np.inf)
for a, b in all_boundary_segments:
    path_boundary_distances = np.minimum(
        path_boundary_distances,
        point_segment_distances(path_points, a, b)
    )

path_length = float(
    np.linalg.norm(np.diff(path_points, axis=0), axis=1).sum()
)
mica_perimeter = float(
    np.linalg.norm(np.diff(np.vstack((boundary, boundary[0])), axis=0), axis=1).sum()
)

report = {
    "status": "EXPLORATORY_SURFACE_GEODESIC_CANDIDATE",
    "source": "Person 4 MHR original_vertices and faces",
    "boundary_source": "fresh_mica_boundary_component_1.npy",
    "method": "Mesh-edge shortest paths with MICA boundary proximity penalty",
    "mhr_vertex_count": int(len(V)),
    "mhr_face_count": int(len(F)),
    "mhr_unique_edge_count": int(len(edges)),
    "mica_boundary_point_count": int(len(boundary)),
    "anchor_count": int(len(anchors)),
    "unique_anchor_count": int(len(np.unique(anchors))),
    "anchor_projection_distance_mm": {
        "mean": float(np.mean(anchor_distances) * 1000),
        "max": float(np.max(anchor_distances) * 1000)
    },
    "path_vertex_count": int(len(path_indices)),
    "surface_path_length_mm": path_length * 1000,
    "mica_boundary_perimeter_mm": mica_perimeter * 1000,
    "path_to_mica_boundary_distance_mm": {
        "mean": float(np.mean(path_boundary_distances) * 1000),
        "median": float(np.median(path_boundary_distances) * 1000),
        "p95": float(np.percentile(path_boundary_distances, 95) * 1000),
        "max": float(np.max(path_boundary_distances) * 1000)
    },
    "distance_penalty": DISTANCE_PENALTY,
    "distance_scale_mm": DISTANCE_SCALE * 1000,
    "segments": segment_reports,
    "warning": (
        "A connected path on the MHR surface is not automatically an anatomical "
        "neck seam. Inspect the exported GLB before considering any mesh cut."
    )
}

np.savez_compressed(
    OUT / "geodesic_neck_path_candidate.npz",
    path_vertex_indices=path_indices,
    path_vertices=path_points,
    anchor_vertex_indices=anchors,
    anchor_projection_distances=np.asarray(anchor_distances),
    mica_boundary=boundary
)

with open(OUT / "geodesic_neck_path_report.json", "w") as f:
    json.dump(report, f, indent=2)

# Build a thin orange tube along the candidate path for visual inspection.
def make_tube(points, radius=0.0015, sides=6):
    rings = []
    count = len(points)
    for i in range(count):
        tangent = points[(i + 1) % count] - points[(i - 1) % count]
        tangent /= max(np.linalg.norm(tangent), 1e-12)

        reference = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(tangent, reference)) > 0.90:
            reference = np.array([0.0, 1.0, 0.0])

        u = np.cross(tangent, reference)
        u /= max(np.linalg.norm(u), 1e-12)
        v = np.cross(tangent, u)
        v /= max(np.linalg.norm(v), 1e-12)

        ring = []
        for k in range(sides):
            angle = 2.0 * np.pi * k / sides
            ring.append(
                points[i] + radius * (
                    np.cos(angle) * u + np.sin(angle) * v
                )
            )
        rings.append(ring)

    vertices = np.asarray(rings, dtype=np.float64).reshape(-1, 3)
    faces = []
    for i in range(count):
        ni = (i + 1) % count
        for k in range(sides):
            nk = (k + 1) % sides
            a = i * sides + k
            b = i * sides + nk
            c = ni * sides + nk
            d = ni * sides + k
            faces.extend(([a, b, c], [a, c, d]))

    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.asarray(faces), process=False
    )
    mesh.visual.face_colors = [255, 95, 25, 255]
    return mesh

scene = trimesh.Scene()

body = trimesh.Trimesh(vertices=V, faces=F, process=False)
body.visual.face_colors = [205, 208, 215, 255]
scene.add_geometry(body, node_name="Person4_MHR_body")

tube = make_tube(path_points)
scene.add_geometry(tube, node_name="Geodesic_neck_path_candidate")

# Add the already-aligned MICA head as a visual reference if present.
head_path = (
    ROOT / "mica-output/person4_alignment/mica_head_person4_fresh_aligned.obj"
)
if head_path.exists():
    head = trimesh.load(head_path, force="mesh", process=False)
    if isinstance(head, trimesh.Trimesh):
        head.visual.face_colors = [235, 235, 240, 180]
        scene.add_geometry(head, node_name="Person4_MICA_aligned_head_reference")

scene.export(OUT / "geodesic_neck_path_diagnostic.glb")

print(json.dumps(report, indent=2))
print("\nCreated:")
print(OUT / "geodesic_neck_path_candidate.npz")
print(OUT / "geodesic_neck_path_report.json")
print(OUT / "geodesic_neck_path_diagnostic.glb")

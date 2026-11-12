from pathlib import Path
from collections import deque
import csv
import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
AUDIT = ALIGN / "ANATOMICAL_TARGET_AUDIT_V1"
OUT = ALIGN / "EXACT_SURFACE_CORRESPONDENCE_V1"
OUT.mkdir(parents=True, exist_ok=True)

MHR_PATH = ROOT / "vastra.npz"
MICA_PATH = ALIGN / "mica_head_person4_fresh_aligned.obj"
BOUNDARY_PATH = ALIGN / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
V4_PATH = ALIGN / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

for p in (MHR_PATH, MICA_PATH, BOUNDARY_PATH, V4_PATH):
    if not p.exists():
        raise FileNotFoundError(f"Missing required artifact: {p}")

mhr = np.load(MHR_PATH)
V = np.asarray(mhr["original_vertices"], dtype=np.float64)
F = np.asarray(mhr["faces"], dtype=np.int64)

mica = trimesh.load(MICA_PATH, force="mesh", process=False)
MV = np.asarray(mica.vertices, dtype=np.float64)
MF = np.asarray(mica.faces, dtype=np.int64)
boundary_ids = np.load(BOUNDARY_PATH).astype(np.int64)
B = MV[boundary_ids]

v4 = np.load(V4_PATH)
V4_ANCHORS = np.asarray(v4["anchors"], dtype=np.float64)

if len(B) != 30 or len(V4_ANCHORS) != 30:
    raise ValueError("Expected 30 ordered boundary points and 30 V4 anchors.")

body = trimesh.Trimesh(vertices=V, faces=F, process=False)
triangles = V[F]
centroids = triangles.mean(axis=1)
centroid_tree = cKDTree(centroids)
face_normals = np.asarray(body.face_normals)

def closest_point_on_candidate_triangles(point, face_ids):
    candidate_triangles = triangles[face_ids]
    points = np.repeat(point[None, :], len(face_ids), axis=0)
    closest = trimesh.triangles.closest_point(candidate_triangles, points)
    d2 = np.sum((closest - point[None, :]) ** 2, axis=1)
    best = int(np.argmin(d2))
    return closest[best], int(face_ids[best]), float(np.sqrt(d2[best]))

# Use many centroid candidates, then exact point-to-triangle distance
# within that candidate set. Increase K if the search audit indicates
# candidate truncation may be affecting results.
K = min(128, len(F))
projected = []
face_ids = []
distances = []
normal_dots = []
candidate_counts = []

for i, point in enumerate(B):
    _, candidate_ids = centroid_tree.query(point, k=K)
    candidate_ids = np.atleast_1d(candidate_ids).astype(np.int64)
    q, face_id, distance = closest_point_on_candidate_triangles(
        point, candidate_ids
    )
    projected.append(q)
    face_ids.append(face_id)
    distances.append(distance)
    candidate_counts.append(len(candidate_ids))

    # Compare MICA boundary vertex normal with target MHR face normal.
    n_mica = np.asarray(mica.vertex_normals)[boundary_ids[i]]
    n_mhr = face_normals[face_id]
    normal_dots.append(float(np.dot(n_mica, n_mhr)))

P = np.asarray(projected)
face_ids = np.asarray(face_ids, dtype=np.int64)
distances = np.asarray(distances, dtype=np.float64)
normal_dots = np.asarray(normal_dots, dtype=np.float64)

def perimeter(points):
    return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())

def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }

# Face adjacency and connected-component analysis for projected target faces.
adj = [set() for _ in range(len(F))]
for a, b in np.asarray(body.face_adjacency, dtype=np.int64):
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

target_set = set(map(int, face_ids))
components = []
remaining = set(target_set)

while remaining:
    start = remaining.pop()
    component = [start]
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v in remaining:
                remaining.remove(v)
                component.append(v)
                queue.append(v)
    components.append(component)

# Count distinct projected target triangles and cyclic jumps in face adjacency.
unique_faces = len(set(map(int, face_ids)))
cyclic_face_jumps = []
for i in range(len(face_ids)):
    a = int(face_ids[i])
    b = int(face_ids[(i + 1) % len(face_ids)])
    cyclic_face_jumps.append(0 if a == b else (1 if b in adj[a] else 2))

# Build a small one-ring face patch around all target faces for visual inspection.
patch_faces = set(target_set)
for fid in list(target_set):
    patch_faces.update(adj[fid])
patch_faces = np.asarray(sorted(patch_faces), dtype=np.int64)
patch_vertex_ids = np.unique(F[patch_faces])
patch_remap = {int(old): i for i, old in enumerate(patch_vertex_ids)}
patch_F = np.vectorize(patch_remap.get)(F[patch_faces])
patch_V = V[patch_vertex_ids]

rows = []
for i in range(len(B)):
    rows.append({
        "boundary_order": i,
        "mica_vertex_id": int(boundary_ids[i]),
        "target_mhr_face_id": int(face_ids[i]),
        "distance_to_mhr_triangle_mm": float(distances[i] * 1000),
        "projected_x": float(P[i, 0]),
        "projected_y": float(P[i, 1]),
        "projected_z": float(P[i, 2]),
        "delta_x_mm": float((P[i, 0] - B[i, 0]) * 1000),
        "delta_y_mm": float((P[i, 1] - B[i, 1]) * 1000),
        "delta_z_mm": float((P[i, 2] - B[i, 2]) * 1000),
        "mica_to_mhr_face_normal_dot": float(normal_dots[i]),
        "cyclic_face_adjacency_jump": int(cyclic_face_jumps[i]),
    })

with (OUT / "exact_triangle_correspondence.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

# Export a diagnostic scene: original body/head, target patch,
# MICA boundary, exact triangle projections, and connectors.
scene = trimesh.Scene()

body_vis = body.copy()
body_vis.visual.face_colors = [165, 175, 190, 255]
scene.add_geometry(body_vis, node_name="Person4_MHR_original")

head_vis = trimesh.Trimesh(vertices=MV.copy(), faces=MF.copy(), process=False)
head_vis.visual.face_colors = [215, 165, 135, 255]
scene.add_geometry(head_vis, node_name="MICA_head_original")

patch = trimesh.Trimesh(vertices=patch_V, faces=patch_F, process=False)
patch.visual.face_colors = [75, 190, 220, 150]
scene.add_geometry(patch, node_name="MHR_target_one_ring_patch")

for i, (a, p) in enumerate(zip(B, P)):
    marker_a = trimesh.creation.icosphere(subdivisions=2, radius=0.0038)
    marker_a.apply_translation(a)
    marker_a.visual.vertex_colors = [255, 125, 35, 255]
    scene.add_geometry(marker_a, node_name=f"MICA_boundary_{i:02d}")

    marker_p = trimesh.creation.icosphere(subdivisions=2, radius=0.0038)
    marker_p.apply_translation(p)
    marker_p.visual.vertex_colors = [30, 235, 245, 255]
    scene.add_geometry(marker_p, node_name=f"Exact_MHR_projection_{i:02d}")

    vec = p - a
    length = float(np.linalg.norm(vec))
    if length > 1e-9:
        connector = trimesh.creation.cylinder(
            radius=0.0007, height=length, sections=6
        )
        connector.apply_transform(
            trimesh.geometry.align_vectors([0, 0, 1], vec / length)
        )
        connector.apply_translation((a + p) / 2)
        connector.visual.face_colors = [245, 205, 45, 255]
        scene.add_geometry(connector, node_name=f"Projection_connector_{i:02d}")

# Draw exact projected contour as a path.
scene.add_geometry(
    trimesh.load_path(np.vstack([P, P[0]])),
    node_name="Exact_MHR_projected_loop"
)

glb_path = OUT / "exact_triangle_correspondence_inspection.glb"
scene.export(glb_path)

# Compare the exact triangle projection against previous V4 targets.
v4_dist = np.linalg.norm(P - V4_ANCHORS, axis=1) * 1000.0
projected_loop_perimeter = perimeter(P) * 1000.0
mica_loop_perimeter = perimeter(B) * 1000.0

report = {
    "status": "EXACT_TRIANGLE_SURFACE_CORRESPONDENCE_ANALYZED",
    "method": (
        "For each MICA boundary point, query 128 nearest MHR triangle centroids, "
        "then calculate exact closest point on each candidate triangle."
    ),
    "source_mesh": {
        "mhr_vertices": int(len(V)),
        "mhr_faces": int(len(F)),
        "mica_vertices": int(len(MV)),
        "mica_faces": int(len(MF)),
    },
    "correspondence": {
        "point_count": int(len(B)),
        "distance_to_mhr_triangle_mm": stats(distances * 1000),
        "normal_dot": stats(normal_dots),
        "unique_target_triangle_count": int(unique_faces),
        "target_triangle_connected_components": int(len(components)),
        "target_component_sizes_faces": sorted(
            [len(c) for c in components], reverse=True
        ),
        "cyclic_face_adjacency_jump_counts": {
            "same_face": int(sum(x == 0 for x in cyclic_face_jumps)),
            "adjacent_faces": int(sum(x == 1 for x in cyclic_face_jumps)),
            "non_adjacent_faces": int(sum(x == 2 for x in cyclic_face_jumps)),
        },
        "candidate_triangle_count_per_point": int(K),
    },
    "loop_geometry": {
        "mica_boundary_perimeter_mm": mica_loop_perimeter,
        "exact_projected_loop_perimeter_mm": projected_loop_perimeter,
        "projected_to_mica_perimeter_ratio": (
            projected_loop_perimeter / mica_loop_perimeter
            if mica_loop_perimeter > 0 else None
        ),
        "projected_loop_centroid_shift_mm": float(
            np.linalg.norm(P.mean(axis=0) - B.mean(axis=0)) * 1000
        ),
    },
    "comparison_with_v4": {
        "exact_projection_to_v4_anchor_distance_mm": stats(v4_dist),
    },
    "interpretation_limits": [
        "The closest point on a triangle is a geometric correspondence, not an anatomical label.",
        "A coherent connected target patch does not by itself prove the contour is a neck seam.",
        "Centroid candidate search is approximate globally; it uses exact point-to-triangle distance within the 128 selected candidate faces.",
        "No MICA or MHR geometry, topology, or skeleton was modified.",
    ],
    "outputs": {
        "glb": str(glb_path),
        "csv": str(OUT / "exact_triangle_correspondence.csv"),
        "report": str(OUT / "exact_triangle_correspondence_report.json"),
    },
}

(OUT / "exact_triangle_correspondence_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nCreated:", OUT)

import json
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
MESH_FILE = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
CANDIDATE_FILE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION/candidate_81.npy"
TARGET_FILE = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"

OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_FEASIBILITY_V1"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
VERTEX_TOL_MM = 0.05
TARGET_TOL_MM = 0.10
TARGET_INDICES = np.array([
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
], dtype=int)

data = np.load(MESH_FILE)
vertices = data["refined_vertices"].astype(np.float64)
faces = data["refined_faces"].astype(np.int64)
points = np.load(CANDIDATE_FILE).astype(np.float64)
targets = np.load(TARGET_FILE).astype(np.float64)

if points.shape != (120, 3):
    raise ValueError(f"Expected candidate (120,3), got {points.shape}")
if targets.shape != (30, 3):
    raise ValueError(f"Expected 30 targets, got {targets.shape}")

if not np.isfinite(points).all():
    raise ValueError("Candidate contains NaN or infinite coordinates.")

closure_gap_mm = np.linalg.norm(points[0] - points[-1]) * MM
if closure_gap_mm > 0.1:
    raise ValueError(f"Candidate is not closed: {closure_gap_mm:.6f} mm")

if not np.allclose(points[TARGET_INDICES], targets, atol=1e-8):
    raise ValueError("Candidate does not preserve the 30 target positions.")

print("Mesh:", vertices.shape, faces.shape)
print("Candidate:", points.shape)
print("Closure gap:", closure_gap_mm, "mm")

# Mesh edge incidence and edge lookup.
all_edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
])
all_edges.sort(axis=1)
unique_edges, edge_counts = np.unique(
    all_edges, axis=0, return_counts=True
)
edge_set = {tuple(map(int, e)) for e in unique_edges}

boundary_edges = int(np.sum(edge_counts == 1))
nonmanifold_edges = int(np.sum(edge_counts > 2))

# Vertex and triangle spatial indexes.
vertex_tree = cKDTree(vertices)
triangles = vertices[faces]
centroids = triangles.mean(axis=1)
centroid_tree = cKDTree(centroids)

def closest_target_face(point):
    k = min(128, len(faces))
    _, ids = centroid_tree.query(point, k=k)
    ids = np.atleast_1d(ids).astype(int)
    closest = trimesh.triangles.closest_point(
        triangles[ids],
        np.repeat(point[None, :], len(ids), axis=0)
    )
    distances = np.linalg.norm(closest-point[None, :], axis=1)
    best = int(np.argmin(distances))
    fid = int(ids[best])
    return fid, closest[best], float(distances[best])

def barycentric(point, tri):
    a, b, c = tri
    v0, v1, v2 = b-a, c-a, point-a
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)
    den = d00*d11-d01*d01
    if abs(den) < 1e-20:
        return np.array([np.nan, np.nan, np.nan])
    v = (d11*d20-d01*d21)/den
    w = (d00*d21-d01*d20)/den
    return np.array([1-v-w, v, w])

target_face_info = {}
target_face_errors = []
target_barycentric = []

for target_id, point_index in enumerate(TARGET_INDICES):
    fid, projected, error = closest_target_face(targets[target_id])
    bary = barycentric(projected, triangles[fid])
    face_vertices = set(map(int, faces[fid]))

    target_face_info[int(point_index)] = {
        "target_id": target_id,
        "face_id": fid,
        "face_vertices": face_vertices,
        "projection_error_mm": error*MM,
        "barycentric": bary.tolist(),
    }
    target_face_errors.append(error*MM)
    target_barycentric.append(bary)

# Every non-target contour point must correspond to an MHR mesh vertex.
point_vertex_ids = {}
vertex_mapping_errors = []

for i, point in enumerate(points):
    if i == len(points)-1:
        continue
    if i in target_face_info:
        continue
    distance, vid = vertex_tree.query(point)
    distance_mm = float(distance*MM)
    vertex_mapping_errors.append(distance_mm)
    point_vertex_ids[i] = int(vid)

# Classify every contour segment.
segment_rows = []
edge_aligned_count = 0
target_face_connector_count = 0
invalid_segments = []

for i in range(len(points)-1):
    j = i+1
    a_target = i in target_face_info
    b_target = (j in target_face_info) or (j == len(points)-1)

    row = {"segment": i, "from_point": i, "to_point": j}

    if a_target and b_target:
        row["type"] = "target_to_target"
        row["valid"] = False
        row["reason"] = "Adjacent contour points are both target points."
        invalid_segments.append(row)

    elif a_target or b_target:
        target_index = i if a_target else (0 if j == len(points)-1 else j)
        other_index = i if b_target else j
        info = target_face_info[target_index]
        other_vid = point_vertex_ids[other_index]
        error = info["projection_error_mm"]

        valid = (
            error <= TARGET_TOL_MM
            and other_vid in info["face_vertices"]
        )
        row["type"] = "target_face_connector"
        row["target_face"] = info["face_id"]
        row["mesh_vertex"] = other_vid
        row["target_projection_error_mm"] = error
        row["valid"] = bool(valid)

        if valid:
            target_face_connector_count += 1
        else:
            row["reason"] = (
                "Connector endpoint is not a vertex of the target's "
                "containing triangle, or target projection error is too high."
            )
            invalid_segments.append(row)

    else:
        va = point_vertex_ids[i]
        vb = point_vertex_ids[j]
        key = tuple(sorted((va, vb)))
        valid = (
            vertex_mapping_errors and
            np.linalg.norm(points[i]-vertices[va])*MM <= VERTEX_TOL_MM
            and np.linalg.norm(points[j]-vertices[vb])*MM <= VERTEX_TOL_MM
            and key in edge_set
        )
        row["type"] = "mesh_edge"
        row["mesh_vertices"] = [va, vb]
        row["valid"] = bool(valid)

        if valid:
            edge_aligned_count += 1
        else:
            row["reason"] = (
                "Segment endpoints do not map to a shared MHR mesh edge "
                "within the vertex tolerance."
            )
            invalid_segments.append(row)

    segment_rows.append(row)

# Repeated mesh vertices can indicate self-touching or a non-simple contour.
mapped_ids = list(point_vertex_ids.values())
counts = Counter(mapped_ids)
repeated_vertices = {
    str(vid): [i for i, v in point_vertex_ids.items() if v == vid]
    for vid, count in counts.items() if count > 1
}

# Target face connectivity: duplicate target faces are a warning because
# multiple cuts may need to be arranged inside one triangle.
face_target_counts = Counter(
    info["face_id"] for info in target_face_info.values()
)
reused_target_faces = {
    str(fid): count for fid, count in face_target_counts.items()
    if count > 1
}

# Check mesh connected components.
mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
components = mesh.split(only_watertight=False)

report = {
    "stage": "Non-destructive cut feasibility audit",
    "candidate": str(CANDIDATE_FILE),
    "mesh_vertices": int(len(vertices)),
    "mesh_faces": int(len(faces)),
    "mesh_unique_edges": int(len(unique_edges)),
    "mesh_boundary_edges": boundary_edges,
    "mesh_nonmanifold_edges": nonmanifold_edges,
    "mesh_connected_components": int(len(components)),
    "candidate_point_count": int(len(points)),
    "candidate_closure_gap_mm": float(closure_gap_mm),
    "fixed_target_count": int(len(TARGET_INDICES)),
    "target_projection_mean_mm": float(np.mean(target_face_errors)),
    "target_projection_max_mm": float(np.max(target_face_errors)),
    "target_barycentric_min": float(np.min(target_barycentric)),
    "non_target_vertex_mapping_max_mm": float(max(vertex_mapping_errors)),
    "contour_segment_count": int(len(segment_rows)),
    "mesh_edge_segments": int(edge_aligned_count),
    "target_face_connector_segments": int(target_face_connector_count),
    "invalid_segment_count": int(len(invalid_segments)),
    "invalid_segments": invalid_segments,
    "repeated_mapped_mesh_vertices": repeated_vertices,
    "reused_target_faces": reused_target_faces,
    "target_faces": {
        str(index): {
            "target_id": info["target_id"],
            "face_id": info["face_id"],
            "face_vertices": sorted(info["face_vertices"]),
            "projection_error_mm": info["projection_error_mm"],
            "barycentric": info["barycentric"],
        }
        for index, info in target_face_info.items()
    },
    "segment_classification": segment_rows,
    "limitations": [
        "This stage does not split triangles or modify the mesh.",
        "Face-centroid shortlist is used for target triangle location.",
        "A valid segment classification does not prove the contour is an anatomical seam.",
        "A closed curve on a surface does not alone prove a valid head/body separation.",
        "Actual cut simulation must subdivide target triangles and construct a constrained mesh."
    ],
}

# Initial feasibility status is deliberately conservative.
report["precut_representation_pass"] = (
    closure_gap_mm <= 0.1
    and len(invalid_segments) == 0
    and len(repeated_vertices) == 0
    and nonmanifold_edges == 0
)
report["ready_for_cut_simulation"] = bool(
    report["precut_representation_pass"]
    and len(reused_target_faces) == 0
)

report_path = OUT / "candidate81_cut_feasibility_report.json"
report_path.write_text(json.dumps(report, indent=2))

with (OUT / "contour_segment_classification.csv").open("w") as f:
    import csv
    writer = csv.DictWriter(f, fieldnames=[
        "segment", "from_point", "to_point", "type", "valid",
        "target_face", "mesh_vertex", "mesh_vertices",
        "target_projection_error_mm", "reason"
    ])
    writer.writeheader()
    writer.writerows(segment_rows)

print("\n=== CUT FEASIBILITY REPORT ===")
for key in [
    "mesh_boundary_edges",
    "mesh_nonmanifold_edges",
    "mesh_connected_components",
    "candidate_closure_gap_mm",
    "target_projection_mean_mm",
    "target_projection_max_mm",
    "non_target_vertex_mapping_max_mm",
    "mesh_edge_segments",
    "target_face_connector_segments",
    "invalid_segment_count",
    "repeated_mapped_mesh_vertices",
    "reused_target_faces",
    "precut_representation_pass",
    "ready_for_cut_simulation",
]:
    print(f"{key}: {report[key]}")

if invalid_segments:
    print("\nINVALID SEGMENTS:")
    for row in invalid_segments:
        print(row)

print("\nReport:", report_path)

from pathlib import Path
import csv
import json
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation")
ALIGN = ROOT / "mica-output/person4_alignment"
CANDIDATE_DIR = ALIGN / "MICA_LOWER_HEAD_DEFORMATION_V1"
OUT = ALIGN / "MICA_DEFORMATION_QUALITY_AUDIT_V1"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = ALIGN / "mica_head_person4_fresh_aligned.obj"
CANDIDATE = CANDIDATE_DIR / "mica_lower_head_deformed_candidate.obj"
BOUNDARY = ALIGN / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"

LANDMARK_CANDIDATES = [
    ALIGN / "mica_landmarks_person4_fresh_aligned.npy",
    ALIGN / "mica_flame_68_landmarks_fresh.npy",
    ALIGN / "mica-output/mica_landmarks_person4_fresh_aligned.npy",
]

for p in (SOURCE, CANDIDATE, BOUNDARY):
    if not p.exists():
        raise FileNotFoundError(f"Missing required input: {p}")

src = trimesh.load(SOURCE, force="mesh", process=False)
cand = trimesh.load(CANDIDATE, force="mesh", process=False)

V0 = np.asarray(src.vertices, dtype=np.float64)
V1 = np.asarray(cand.vertices, dtype=np.float64)
F0 = np.asarray(src.faces, dtype=np.int64)
F1 = np.asarray(cand.faces, dtype=np.int64)

if V0.shape != V1.shape or not np.array_equal(F0, F1):
    raise ValueError("Source and candidate topology differ; audit aborted.")

D = V1 - V0
motion = np.linalg.norm(D, axis=1)
boundary_ids = np.load(BOUNDARY).astype(np.int64)

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "min": float(np.min(x)),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p95": float(np.percentile(x, 95)),
        "max": float(np.max(x)),
    }

# ------------------------------------------------------------
# 1. Facial landmark preservation.
# ------------------------------------------------------------
landmark_path = next(
    (p for p in LANDMARK_CANDIDATES if p.exists()), None
)
landmark_report = {
    "available": False,
    "reason": "No known aligned 68-point landmark file found.",
}
landmark_rows = []

if landmark_path is not None:
    L = np.asarray(np.load(landmark_path), dtype=np.float64)
    if L.ndim == 3 and L.shape[0] == 1:
        L = L[0]
    if L.ndim != 2 or L.shape[1] != 3:
        raise ValueError(f"Unexpected landmark shape: {L.shape}")

    tree = cKDTree(V0)
    nearest_dist, nearest_ids = tree.query(L, k=1)
    landmark_motion = motion[nearest_ids]

    for i in range(len(L)):
        landmark_rows.append({
            "landmark_index": i,
            "nearest_source_vertex_id": int(nearest_ids[i]),
            "landmark_to_source_vertex_mm": float(nearest_dist[i] * 1000),
            "nearest_vertex_deformation_mm": float(
                landmark_motion[i] * 1000
            ),
        })

    landmark_report = {
        "available": True,
        "source_file": str(landmark_path),
        "landmark_count": int(len(L)),
        "nearest_source_vertex_distance_mm": stats(nearest_dist * 1000),
        "nearest_vertex_deformation_mm": stats(
            landmark_motion * 1000
        ),
        "landmarks_with_nearest_vertex_motion_over_1mm": int(
            np.sum(landmark_motion > 0.001)
        ),
        "note": (
            "This measures deformation at each landmark's nearest source "
            "vertex. It is not a re-detection of facial landmarks on the "
            "deformed surface."
        ),
    }

    with (OUT / "facial_landmark_vertex_audit.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(landmark_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(landmark_rows)

# ------------------------------------------------------------
# 2. Displacement smoothness over mesh edges.
# ------------------------------------------------------------
edges = np.vstack([
    F0[:, [0, 1]],
    F0[:, [1, 2]],
    F0[:, [2, 0]],
])
edges = np.unique(np.sort(edges, axis=1), axis=0)

edge_lengths = np.linalg.norm(
    V0[edges[:, 0]] - V0[edges[:, 1]], axis=1
)
edge_delta = np.linalg.norm(
    D[edges[:, 0]] - D[edges[:, 1]], axis=1
)

edge_gradient = edge_delta / np.maximum(edge_lengths, 1e-12)

# Per-vertex displacement Laplacian: difference from neighbor average.
neighbors = [set() for _ in range(len(V0))]
for a, b in edges:
    neighbors[int(a)].add(int(b))
    neighbors[int(b)].add(int(a))

laplacian = np.zeros_like(D)
for i, ns in enumerate(neighbors):
    if ns:
        laplacian[i] = D[i] - D[list(ns)].mean(axis=0)

laplacian_mag = np.linalg.norm(laplacian, axis=1)

# ------------------------------------------------------------
# 3. Triangle distortion and orientation.
# ------------------------------------------------------------
mesh0 = trimesh.Trimesh(vertices=V0, faces=F0, process=False)
mesh1 = trimesh.Trimesh(vertices=V1, faces=F1, process=False)

area0 = np.asarray(mesh0.area_faces)
area1 = np.asarray(mesh1.area_faces)
area_ratio = area1 / np.maximum(area0, 1e-15)

normal_dot = np.einsum(
    "ij,ij->i",
    np.asarray(mesh0.face_normals),
    np.asarray(mesh1.face_normals),
)

# Identify worst affected faces.
worst_area_ids = np.argsort(np.abs(np.log(np.maximum(area_ratio, 1e-12))))[-20:]
worst_normal_ids = np.argsort(normal_dot)[:20]

with (OUT / "worst_triangle_distortion.csv").open(
    "w", newline=""
) as f:
    fields = [
        "face_id", "area_ratio", "normal_dot",
        "source_area_mm2", "candidate_area_mm2"
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    ids = sorted(set(map(int, worst_area_ids)) |
                 set(map(int, worst_normal_ids)))
    for i in ids:
        writer.writerow({
            "face_id": i,
            "area_ratio": float(area_ratio[i]),
            "normal_dot": float(normal_dot[i]),
            "source_area_mm2": float(area0[i] * 1e6),
            "candidate_area_mm2": float(area1[i] * 1e6),
        })

# ------------------------------------------------------------
# 4. Self-intersection check, only if FCL is installed.
# ------------------------------------------------------------
self_intersection = {
    "available": False,
    "status": "NOT_TESTED",
    "reason": "python-fcl collision backend is not installed.",
}
try:
    manager = trimesh.collision.CollisionManager()
    manager.add_object("candidate", mesh1)
    collision = manager.in_collision_internal()
    self_intersection = {
        "available": True,
        "status": "INTERSECTION_DETECTED" if collision else "NO_INTERSECTION_DETECTED",
        "collision_result": str(collision),
        "note": (
            "Uses the installed FCL collision backend. A no-collision "
            "result is limited to the backend's mesh collision test."
        ),
    }
except Exception as exc:
    self_intersection = {
        "available": False,
        "status": "NOT_TESTED",
        "reason": f"{type(exc).__name__}: {exc}",
    }

# ------------------------------------------------------------
# 5. Boundary fit and untouched region.
# ------------------------------------------------------------
boundary_motion = motion[boundary_ids]
unchanged = motion < 1e-8

# Vertices with large displacement, to locate the deformation footprint.
over_1mm = int(np.sum(motion > 0.001))
over_5mm = int(np.sum(motion > 0.005))
over_10mm = int(np.sum(motion > 0.010))

report = {
    "status": "DEFORMATION_QUALITY_AUDIT_COMPLETED",
    "source": str(SOURCE),
    "candidate": str(CANDIDATE),
    "counts": {
        "vertices": int(len(V0)),
        "faces": int(len(F0)),
        "unique_edges": int(len(edges)),
        "boundary_vertices": int(len(boundary_ids)),
    },
    "vertex_displacement_mm": stats(motion * 1000),
    "deformation_footprint": {
        "vertices_over_1mm": over_1mm,
        "vertices_over_5mm": over_5mm,
        "vertices_over_10mm": over_10mm,
        "unchanged_vertices": int(unchanged.sum()),
    },
    "facial_landmark_preservation": landmark_report,
    "displacement_smoothness": {
        "edge_displacement_difference_mm": stats(edge_delta * 1000),
        "edge_displacement_gradient": stats(edge_gradient),
        "vertex_displacement_laplacian_mm": stats(
            laplacian_mag * 1000
        ),
    },
    "triangle_quality": {
        "area_ratio": stats(area_ratio),
        "face_normal_dot": stats(normal_dot),
        "flipped_faces": int(np.sum(normal_dot < 0)),
        "degenerate_faces": int(np.sum(area1 < 1e-12)),
        "faces_area_increase_over_25_percent": int(
            np.sum(area_ratio > 1.25)
        ),
        "faces_area_decrease_over_25_percent": int(
            np.sum(area_ratio < 0.75)
        ),
        "faces_normal_dot_below_0_9": int(np.sum(normal_dot < 0.9)),
        "faces_normal_dot_below_0_8": int(np.sum(normal_dot < 0.8)),
    },
    "self_intersection": self_intersection,
    "limitations": [
        "No source or candidate geometry was modified.",
        "Nearest-vertex landmark movement is a proxy, not semantic landmark re-detection.",
        "Self-intersections are not certified absent if the collision backend is unavailable.",
        "This audit does not validate anatomical correctness of the V4 target contour.",
        "This audit does not weld the MICA and MHR meshes.",
    ],
    "outputs": {
        "report": str(OUT / "deformation_quality_audit_report.json"),
        "landmark_csv": (
            str(OUT / "facial_landmark_vertex_audit.csv")
            if landmark_report["available"] else None
        ),
        "triangle_csv": str(OUT / "worst_triangle_distortion.csv"),
    },
}

(OUT / "deformation_quality_audit_report.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report, indent=2))
print("\nCreated:", OUT)

import json
import numpy as np
import trimesh
from pathlib import Path
from collections import Counter

P = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

ZIPPER_FILE = P / "neck_zipper_candidate.npz"
MICA_FILE = P / "mica_head_surface_cut_candidate_v2.npz"
MHR_FILE = P / "person4_mhr_skinning.npz"

REPORT_DIR = P / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. Load artifacts
# --------------------------------------------------

Z = np.load(ZIPPER_FILE)
C = np.load(MICA_FILE)
W = np.load(MHR_FILE)

V = Z["vertices"].astype(np.float64)
F = Z["faces"].astype(np.int64)

na = len(Z["mica_boundary_vertex_ids"])
nb = len(Z["mhr_boundary_vertex_ids"])

A_ids = Z["mica_boundary_vertex_ids"].astype(np.int64)
B_ids = Z["mhr_boundary_vertex_ids"].astype(np.int64)

A = V[:na]
B = V[na:]

Vmica = C["vertices"].astype(np.float64)
Fmica = C["faces"].astype(np.int64)

Vmhr = W["person4_original_vertices"].astype(np.float64)

assert V.shape == (na + nb, 3), "Unexpected zipper vertex shape"
assert F.ndim == 2 and F.shape[1] == 3, "Invalid triangle array"
assert F.min() >= 0 and F.max() < len(V), "Invalid face indices"
assert len(A_ids) == na and len(B_ids) == nb

assert np.allclose(A, Vmica[A_ids], atol=1e-8), \
    "MICA boundary vertices do not match source mesh"

assert np.allclose(B, Vmhr[B_ids], atol=1e-8), \
    "MHR boundary vertices do not match source mesh"

print("\nARTIFACT VALIDATION")
print("Zipper vertices:", len(V))
print("Zipper triangles:", len(F))

# --------------------------------------------------
# 2. Triangle edge lengths and aspect ratios
# --------------------------------------------------

tri = V[F]

e0 = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
e1 = np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1)
e2 = np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)

edges = np.column_stack((e0, e1, e2))

edge_min = edges.min(axis=1)
edge_max = edges.max(axis=1)

aspect_ratio = edge_max / np.maximum(edge_min, 1e-15)

print("\nEDGE LENGTHS")
print("Minimum:", edges.min())
print("Maximum:", edges.max())
print("Mean:", edges.mean())
print("P95:", np.percentile(edges, 95))

print("\nTRIANGLE ASPECT RATIO")
print("Minimum:", aspect_ratio.min())
print("Maximum:", aspect_ratio.max())
print("Mean:", aspect_ratio.mean())
print("P95:", np.percentile(aspect_ratio, 95))

# --------------------------------------------------
# 3. Triangle areas and minimum angles
# --------------------------------------------------

cross = np.cross(
    tri[:, 1] - tri[:, 0],
    tri[:, 2] - tri[:, 0]
)

double_area = np.linalg.norm(cross, axis=1)
areas = double_area * 0.5

degenerate = areas < 1e-12

def calculate_angle(a, b, opposite):
    denom = np.maximum(a * b, 1e-15)
    cosine = (
        a**2 + b**2 - opposite**2
    ) / (2.0 * denom)

    return np.degrees(
        np.arccos(np.clip(cosine, -1.0, 1.0))
    )

angle0 = calculate_angle(e0, e2, e1)
angle1 = calculate_angle(e0, e1, e2)
angle2 = calculate_angle(e1, e2, e0)

angles = np.column_stack((angle0, angle1, angle2))
min_angles = angles.min(axis=1)

print("\nTRIANGLE QUALITY")
print("Minimum area:", areas.min())
print("Mean area:", areas.mean())
print("Degenerate triangles:", int(degenerate.sum()))
print("Minimum angle:", min_angles.min())
print("Mean minimum angle:", min_angles.mean())
print("Triangles below 10 degrees:", int((min_angles < 10).sum()))

# --------------------------------------------------
# 4. Edge topology
# --------------------------------------------------

all_edges = np.sort(np.vstack((
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
)), axis=1)

unique_edges, counts = np.unique(
    all_edges, axis=0, return_counts=True
)

boundary_edges = unique_edges[counts == 1]
nonmanifold_edges = unique_edges[counts > 2]

expected = {
    tuple(sorted((i, (i + 1) % na)))
    for i in range(na)
}

expected.update({
    tuple(sorted((na + j, na + (j + 1) % nb)))
    for j in range(nb)
})

actual = set(map(tuple, boundary_edges.tolist()))

topology_valid = (
    len(nonmanifold_edges) == 0
    and actual == expected
)

print("\nTOPOLOGY")
print("Unique edges:", len(unique_edges))
print("Boundary edges:", len(boundary_edges))
print("Non-manifold edges:", len(nonmanifold_edges))
print("Expected boundary loops:", len(expected))
print("Boundary topology valid:", topology_valid)

# --------------------------------------------------
# 5. Face normals and winding
# --------------------------------------------------

face_normals = cross / np.maximum(
    double_area[:, None], 1e-15
)

mesh = trimesh.Trimesh(
    vertices=V,
    faces=F,
    process=False
)

winding_consistent = bool(mesh.is_winding_consistent)

# Count adjacent face pairs with strongly opposing normals.
edge_faces = {}

for face_id, face in enumerate(F):
    for u, v in (
        (face[0], face[1]),
        (face[1], face[2]),
        (face[2], face[0])
    ):
        key = tuple(sorted((int(u), int(v))))
        edge_faces.setdefault(key, []).append(face_id)

opposing_pairs = 0
checked_pairs = 0

for adjacent in edge_faces.values():
    if len(adjacent) == 2:
        f1, f2 = adjacent
        dot = np.dot(face_normals[f1], face_normals[f2])
        checked_pairs += 1

        if dot < -0.5:
            opposing_pairs += 1

print("\nNORMAL CONSISTENCY")
print("Winding consistent:", winding_consistent)
print("Internal face pairs:", checked_pairs)
print("Strongly opposing normal pairs:", opposing_pairs)

# --------------------------------------------------
# 6. Source surface normal comparison
# --------------------------------------------------

mica_mesh = trimesh.Trimesh(
    vertices=Vmica,
    faces=Fmica,
    process=False
)

mhr_mesh = trimesh.Trimesh(
    vertices=Vmhr,
    faces=W.get("faces", np.empty((0, 3), dtype=np.int64)),
    process=False
)

mica_normal_valid = (
    len(mica_mesh.faces) > 0
    and A_ids.max() < len(mica_mesh.vertices)
)

mhr_normal_valid = (
    len(mhr_mesh.faces) > 0
    and B_ids.max() < len(mhr_mesh.vertices)
)

normal_results = {}

if mica_normal_valid and mhr_normal_valid:
    source_mica_normals = mica_mesh.vertex_normals[A_ids]
    source_mhr_normals = mhr_mesh.vertex_normals[B_ids]

    bridge_normals = mesh.vertex_normals

    for name, source, bridge in (
        ("MICA", source_mica_normals, bridge_normals[:na]),
        ("MHR", source_mhr_normals, bridge_normals[na:])
    ):
        dots = np.sum(source * bridge, axis=1)

        normal_results[name] = {
            "mean_signed_dot": float(np.mean(dots)),
            "mean_absolute_dot": float(np.mean(np.abs(dots))),
            "min_signed_dot": float(np.min(dots)),
            "max_signed_dot": float(np.max(dots))
        }

        print(f"\n{name} BOUNDARY NORMAL COMPARISON")
        for key, value in normal_results[name].items():
            print(f"{key}: {value:.6f}")
else:
    print("\nSOURCE NORMAL COMPARISON: unavailable")
    print("Check whether person4_original_vertices and faces share indexing.")

# --------------------------------------------------
# 7. Spatial seam correspondence
# --------------------------------------------------

def normalized_progress(points):
    lengths = np.linalg.norm(
        np.roll(points, -1, axis=0) - points,
        axis=1
    )

    return np.concatenate((
        [0.0],
        np.cumsum(lengths[:-1]) / lengths.sum()
    ))

def interpolate_closed(points, parameters, query):
    xp = np.append(parameters, 1.0)
    extended = np.vstack((points, points[0]))

    return np.column_stack([
        np.interp(query, xp, extended[:, axis])
        for axis in range(3)
    ])

pa = normalized_progress(A)
pb = normalized_progress(B)

sample_parameters = np.unique(np.concatenate((pa, pb)))

A_samples = interpolate_closed(A, pa, sample_parameters)
B_samples = interpolate_closed(B, pb, sample_parameters)

seam_distances = np.linalg.norm(
    A_samples - B_samples,
    axis=1
)

print("\nSPATIAL SEAM MISMATCH")
print("Mean:", seam_distances.mean())
print("Maximum:", seam_distances.max())
print("P95:", np.percentile(seam_distances, 95))

# --------------------------------------------------
# 8. Self-intersection attempt
# --------------------------------------------------

intersection_result = {
    "status": "NOT_CHECKED",
    "detail": "Optional python-fcl dependency required"
}

try:
    manager = trimesh.collision.CollisionManager()
    manager.add_object("zipper", mesh)

    collision = manager.in_collision_internal()

    intersection_result = {
        "status": "COLLISION_DETECTED" if collision else "NO_COLLISION_REPORTED",
        "detail": "python-fcl collision query"
    }

except Exception as exc:
    intersection_result = {
        "status": "NOT_CHECKED",
        "detail": str(exc)
    }

print("\nSELF-INTERSECTION CHECK")
print(intersection_result)

# --------------------------------------------------
# 9. Euler characteristic
# --------------------------------------------------

euler_characteristic = (
    len(V) - len(unique_edges) + len(F)
)

print("\nTOPOLOGICAL CHARACTERISTIC")
print("Euler characteristic:", euler_characteristic)
print("Expected annular strip:", 0)

# --------------------------------------------------
# 10. Report
# --------------------------------------------------

report = {
    "artifact": str(ZIPPER_FILE),
    "vertices": int(len(V)),
    "triangles": int(len(F)),
    "unique_edges": int(len(unique_edges)),
    "boundary_edges": int(len(boundary_edges)),
    "nonmanifold_edges": int(len(nonmanifold_edges)),
    "topology_valid": bool(topology_valid),
    "euler_characteristic": int(euler_characteristic),
    "winding_consistent": winding_consistent,
    "opposing_normal_pairs": int(opposing_pairs),
    "triangle_quality": {
        "min_area": float(areas.min()),
        "mean_area": float(areas.mean()),
        "degenerate_count": int(degenerate.sum()),
        "min_angle_degrees": float(min_angles.min()),
        "mean_min_angle_degrees": float(min_angles.mean()),
        "triangles_below_10_degrees": int((min_angles < 10).sum()),
        "max_aspect_ratio": float(aspect_ratio.max()),
        "mean_aspect_ratio": float(aspect_ratio.mean()),
        "p95_aspect_ratio": float(np.percentile(aspect_ratio, 95))
    },
    "edge_lengths": {
        "min": float(edges.min()),
        "max": float(edges.max()),
        "mean": float(edges.mean()),
        "p95": float(np.percentile(edges, 95))
    },
    "seam_mismatch": {
        "mean": float(seam_distances.mean()),
        "max": float(seam_distances.max()),
        "p95": float(np.percentile(seam_distances, 95))
    },
    "source_normal_comparison": normal_results,
    "self_intersection": intersection_result
}

report_file = REPORT_DIR / "neck_zipper_validation.json"

with open(report_file, "w") as f:
    json.dump(report, f, indent=2)

print("\nVALIDATION REPORT SAVED")
print(report_file)

print("\nSTRUCTURAL RESULT:",
      "PASS" if topology_valid and winding_consistent
      and len(nonmanifold_edges) == 0
      else "FAIL")

print("\nNOTE: Geometric quality, surface continuity and collision")
print("must be reviewed separately before production integration.")

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
V2 = ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy"
TARGETS = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"
OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
CORRIDOR_MM = 10.0
TURN_WEIGHT_MM = 8.0
ITERATIONS = 12
TARGET_INDICES = np.array([
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
], dtype=int)

data = np.load(V4)
vertices = data["refined_vertices"].astype(np.float64)
faces = data["refined_faces"].astype(np.int64)
v4_route = data["route_points"].astype(np.float64)
points = np.load(V2).astype(np.float64)
targets = np.load(TARGETS).astype(np.float64)

if points.shape != (120, 3):
    raise ValueError(f"Expected V2 shape (120,3), got {points.shape}")
if targets.shape != (30, 3):
    raise ValueError("Expected 30 fixed targets.")
if not np.allclose(points[TARGET_INDICES], targets, atol=1e-8):
    raise ValueError("V2 target positions do not match the expected indices.")

print("Building mesh adjacency...")
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
])
edges.sort(axis=1)
edges = np.unique(edges, axis=0)

adj = [set() for _ in range(len(vertices))]
for a, b in edges:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

# Target face vertices provide valid surface connectors to exact target points.
triangles = vertices[faces]
centroids = triangles.mean(axis=1)
centroid_tree = cKDTree(centroids)

def target_face_vertices(p):
    _, ids = centroid_tree.query(p, k=min(128, len(faces)))
    ids = np.atleast_1d(ids)
    closest = trimesh.triangles.closest_point(
        triangles[ids], np.repeat(p[None, :], len(ids), axis=0)
    )
    best = int(np.argmin(np.linalg.norm(closest-p[None, :], axis=1)))
    return set(map(int, faces[int(ids[best])]))

target_face_map = {
    int(index): target_face_vertices(targets[k])
    for k, index in enumerate(TARGET_INDICES)
}
fixed = set(map(int, TARGET_INDICES))
fixed.add(len(points)-1)  # repeated closing point

# Map all non-target contour points to their nearest refined mesh vertex.
vertex_tree = cKDTree(vertices)
mapped = np.empty(len(points), dtype=np.int64)
mapping_errors = []

for i, p in enumerate(points):
    if i in fixed:
        mapped[i] = -1
        continue
    d, vid = vertex_tree.query(p)
    mapped[i] = int(vid)
    mapping_errors.append(float(d*MM))

if max(mapping_errors, default=0) > 0.05:
    raise RuntimeError(
        "V2 points do not map closely enough to refined mesh vertices. "
        f"Maximum mapping error: {max(mapping_errors):.6f} mm"
    )

# Use the original V4 route to enforce the same 10 mm search corridor.
route_samples = []
for a, b in zip(v4_route, np.roll(v4_route, -1, axis=0)):
    length = np.linalg.norm(b-a)
    n = max(1, int(np.ceil(length / (1.0/MM))))
    route_samples.extend(a + (b-a)*(k/n) for k in range(n))
route_samples = np.asarray(route_samples)
route_tree = cKDTree(route_samples)

corridor_dist, _ = route_tree.query(vertices, k=1)
allowed = corridor_dist <= CORRIDOR_MM/MM

# Fixed target connectors must be able to reach their containing face.
for face_vertices in target_face_map.values():
    allowed[list(face_vertices)] = True

def turn_cost(a, b, c):
    u = b-a
    v = c-b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        return 2.0 * TURN_WEIGHT_MM
    cosine = np.clip(np.dot(u, v)/(nu*nv), -1.0, 1.0)
    return TURN_WEIGHT_MM * (1.0-cosine)

def local_objective(arr, i):
    n = len(arr)
    im2, im1 = (i-2) % (n-1), (i-1) % (n-1)
    ip1, ip2 = (i+1) % (n-1), (i+2) % (n-1)

    length = (
        np.linalg.norm(arr[i]-arr[im1]) +
        np.linalg.norm(arr[ip1]-arr[i])
    ) * MM

    curvature = 0.0
    curvature += turn_cost(arr[im2], arr[im1], arr[i])
    curvature += turn_cost(arr[im1], arr[i], arr[ip1])
    curvature += turn_cost(arr[i], arr[ip1], arr[ip2])
    return length + curvature

def candidate_vertices(i):
    n = len(points)
    prev_i = (i-1) % (n-1)
    next_i = (i+1) % (n-1)

    prev_anchor = prev_i in target_face_map
    next_anchor = next_i in target_face_map

    if prev_anchor and next_anchor:
        candidates = target_face_map[prev_i] & target_face_map[next_i]
    elif prev_anchor:
        candidates = target_face_map[prev_i] & adj[mapped[next_i]]
    elif next_anchor:
        candidates = target_face_map[next_i] & adj[mapped[prev_i]]
    else:
        candidates = adj[mapped[prev_i]] & adj[mapped[next_i]]

    candidates = {
        int(v) for v in candidates
        if allowed[int(v)]
    }
    candidates.add(int(mapped[i]))
    return sorted(candidates)

# Work on a closed contour with one duplicate endpoint.
work = points.copy()
initial = points.copy()
initial_length = float(np.linalg.norm(np.diff(work, axis=0), axis=1).sum()*MM)

print("Starting contour-wide mesh refinement...")
print("Initial length:", round(initial_length, 3), "mm")
print("Fixed targets:", len(TARGET_INDICES))
print("Corridor width:", CORRIDOR_MM, "mm")

for iteration in range(ITERATIONS):
    changes = 0
    improvement = 0.0

    # Alternate traversal direction to reduce directional update bias.
    indices = range(1, len(work)-1)
    if iteration % 2:
        indices = reversed(list(indices))

    for i in indices:
        if i in fixed:
            continue

        choices = candidate_vertices(i)
        if len(choices) <= 1:
            continue

        old_id = int(mapped[i])
        old_cost = local_objective(work, i)
        best_id, best_cost = old_id, old_cost

        for vid in choices:
            candidate = vertices[vid]
            if np.linalg.norm(candidate-work[(i-1) % (len(work)-1)]) < 1e-10:
                continue
            if np.linalg.norm(candidate-work[(i+1) % (len(work)-1)]) < 1e-10:
                continue

            test = work.copy()
            test[i] = candidate
            cost = local_objective(test, i)

            if cost < best_cost - 1e-7:
                best_id, best_cost = vid, cost

        if best_id != old_id:
            work[i] = vertices[best_id]
            mapped[i] = best_id
            changes += 1
            improvement += old_cost-best_cost

    work[-1] = work[0]
    length = float(np.linalg.norm(np.diff(work, axis=0), axis=1).sum()*MM)
    print(
        f"Iteration {iteration+1:02d}: changes={changes}, "
        f"length={length:.3f} mm, local objective improvement={improvement:.4f}"
    )
    if changes == 0:
        print("Converged: no improving local mesh-vertex updates.")
        break

# Reconfirm exact target constraints.
target_errors = np.linalg.norm(
    work[TARGET_INDICES]-targets, axis=1
)*MM
if target_errors.max() > 1e-6:
    raise RuntimeError("Fixed target constraint was violated.")

# Basic geometry diagnostics.
edges_vec = np.diff(work, axis=0)
edge_lengths = np.linalg.norm(edges_vec, axis=1)*MM
angles = []
for i in range(1, len(work)-1):
    a = work[i]-work[i-1]
    b = work[i+1]-work[i]
    den = np.linalg.norm(a)*np.linalg.norm(b)
    if den > 1e-15:
        angles.append(np.degrees(np.arccos(np.clip(np.dot(a,b)/den, -1, 1))))
angles = np.asarray(angles)

# Exact surface sampling against a local triangle-centroid shortlist.
samples = []
for a, b in zip(work[:-1], work[1:]):
    length = np.linalg.norm(b-a)
    count = max(1, int(np.ceil(length/(2.0/MM))))
    for k in range(count):
        samples.append(a+(b-a)*(k/count))
samples.append(work[-1])
samples = np.asarray(samples)

_, face_ids = centroid_tree.query(samples, k=min(64, len(faces)))
face_ids = np.atleast_2d(face_ids)
if face_ids.shape[0] != len(samples):
    face_ids = face_ids.T
tri = triangles[face_ids]
surface_d = trimesh.triangles.closest_point(
    tri.reshape(-1, 3, 3),
    np.repeat(samples, face_ids.shape[1], axis=0)
)
surface_d = np.linalg.norm(
    surface_d-np.repeat(samples, face_ids.shape[1], axis=0), axis=1
).reshape(len(samples), -1).min(axis=1)*MM

# Nonlocal segment clearance; ignore nearby edges around shared vertices.
def segment_distance(p1, q1, p2, q2):
    u, v, w = q1-p1, q2-p2, p1-p2
    aa, bb, cc = np.dot(u,u), np.dot(u,v), np.dot(v,v)
    dd, ee = np.dot(u,w), np.dot(v,w)
    D = aa*cc-bb*bb
    small = 1e-12
    if D < small:
        sN, sD, tN, tD = 0.0, 1.0, ee, cc
    else:
        sN, tN = bb*ee-cc*dd, aa*ee-bb*dd
        sD = tD = D
        if sN < 0:
            sN, tN, tD = 0.0, ee, cc
        elif sN > sD:
            sN, tN, tD = sD, ee+bb, cc
    if tN < 0:
        tN = 0.0
        if -dd < 0: sN, sD = 0.0, 1.0
        elif -dd > aa: sN, sD = 1.0, 1.0
        else: sN, sD = -dd, aa
    elif tN > tD:
        tN = tD
        if -dd+bb < 0: sN, sD = 0.0, 1.0
        elif -dd+bb > aa: sN, sD = 1.0, 1.0
        else: sN, sD = -dd+bb, aa
    sc = 0.0 if abs(sN)<small else sN/sD
    tc = 0.0 if abs(tN)<small else tN/tD
    return np.linalg.norm(w+sc*u-tc*v)

E = len(work)-1
min_clearance = float("inf")
close_pairs = []
for i in range(E):
    for j in range(i+1, E):
        separation = min(j-i, E-(j-i))
        if separation <= 2:
            continue
        d = segment_distance(work[i], work[i+1], work[j], work[j+1])*MM
        min_clearance = min(min_clearance, d)
        if d < 2.0:
            close_pairs.append([i, j, float(d)])

new_length = float(edge_lengths.sum())
report = {
    "method": "Contour-wide coordinate refinement on refined MHR mesh",
    "iterations_requested": ITERATIONS,
    "corridor_width_mm": CORRIDOR_MM,
    "turn_weight_mm": TURN_WEIGHT_MM,
    "fixed_target_count": len(TARGET_INDICES),
    "maximum_target_error_mm": float(target_errors.max()),
    "initial_v2_length_mm": initial_length,
    "refined_length_mm": new_length,
    "length_change_mm": new_length-initial_length,
    "length_change_percent": 100*(new_length-initial_length)/initial_length,
    "turn_median_deg": float(np.median(angles)),
    "turn_p95_deg": float(np.percentile(angles, 95)),
    "turn_max_deg": float(angles.max()),
    "turns_over_45_deg": int(np.sum(angles>45)),
    "turns_over_90_deg": int(np.sum(angles>90)),
    "turns_over_150_deg": int(np.sum(angles>150)),
    "surface_sample_count": int(len(samples)),
    "surface_distance_mean_mm": float(surface_d.mean()),
    "surface_distance_p95_mm": float(np.percentile(surface_d, 95)),
    "surface_distance_max_mm": float(surface_d.max()),
    "nonlocal_min_clearance_mm": float(min_clearance),
    "nonlocal_pairs_under_2mm": len(close_pairs),
    "nonlocal_close_pairs": close_pairs,
    "mapping_error_max_mm": float(max(mapping_errors, default=0)),
    "limitations": [
        "This is contour-wide local coordinate optimization, not a proven global optimum.",
        "Candidate vertices are restricted to mesh-adjacent updates and the V4 corridor.",
        "Surface distances use sampled points and a nearest-centroid triangle shortlist.",
        "Anatomical seam validity is not established.",
        "No source mesh or skeleton was modified."
    ]
}

np.save(OUT / "global_contour_refinement_v1.npy", work)
(OUT / "global_contour_refinement_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nFINAL REFINEMENT REPORT")
print(json.dumps(report, indent=2))
print("\nSaved candidate:", OUT / "global_contour_refinement_v1.npy")

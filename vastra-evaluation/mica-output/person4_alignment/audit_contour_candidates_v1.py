from pathlib import Path
import csv
import json
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4_FILE = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
V1_FILE = ROOT / "MICA_MHR_SHORTER_ROUTES_V1/shorter_route_candidate_points.npy"
V2_FILE = ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy"
TARGET_FILE = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"
OUT = ROOT / "COMPARATIVE_CONTOUR_AUDIT_V1"
OUT.mkdir(parents=True, exist_ok=True)

def closest_point_on_segment(p, a, b):
    ab = b - a
    den = np.sum(ab * ab, axis=-1)
    t = np.divide(np.sum((p-a)*ab, axis=-1), den,
                  out=np.zeros_like(den), where=den > 1e-15)
    t = np.clip(t, 0.0, 1.0)
    return a + t[..., None] * ab

def point_triangle_distances(points, triangles):
    # points: (M,3), triangles: (M,K,3,3)
    p = points[:, None, :]
    a, b, c = triangles[:, :, 0], triangles[:, :, 1], triangles[:, :, 2]

    ab, ac, ap = b-a, c-a, p-a
    d00 = np.sum(ab*ab, axis=-1)
    d01 = np.sum(ab*ac, axis=-1)
    d11 = np.sum(ac*ac, axis=-1)
    d20 = np.sum(ap*ab, axis=-1)
    d21 = np.sum(ap*ac, axis=-1)
    den = d00*d11 - d01*d01

    v = np.divide(d11*d20-d01*d21, den,
                  out=np.full_like(den, -1.0), where=np.abs(den)>1e-15)
    w = np.divide(d00*d21-d01*d20, den,
                  out=np.full_like(den, -1.0), where=np.abs(den)>1e-15)
    u = 1.0-v-w
    inside = (u >= 0) & (v >= 0) & (w >= 0)
    projected = u[..., None]*a + v[..., None]*b + w[..., None]*c
    plane_d2 = np.sum((p-projected)**2, axis=-1)
    plane_d2 = np.where(inside, plane_d2, np.inf)

    q_ab = closest_point_on_segment(p, a, b)
    q_bc = closest_point_on_segment(p, b, c)
    q_ca = closest_point_on_segment(p, c, a)
    d2 = np.minimum.reduce([
        plane_d2,
        np.sum((p-q_ab)**2, axis=-1),
        np.sum((p-q_bc)**2, axis=-1),
        np.sum((p-q_ca)**2, axis=-1)
    ])
    return np.sqrt(np.maximum(d2, 0.0)).min(axis=1)

def sample_polyline(points, max_spacing_mm=2.0):
    samples = []
    for a, b in zip(points[:-1], points[1:]):
        length = np.linalg.norm(b-a)
        count = max(1, int(np.ceil(length / max_spacing_mm)))
        t = np.arange(count, dtype=float) / count
        samples.extend(a[None, :] + t[:, None]*(b-a)[None, :])
    samples.append(points[-1])
    return np.asarray(samples)

def segment_distance(p1, q1, p2, q2):
    # Robust closest distance between two finite 3D segments.
    u, v, w = q1-p1, q2-p2, p1-p2
    aa, bb, cc = np.dot(u,u), np.dot(u,v), np.dot(v,v)
    dd, ee = np.dot(u,w), np.dot(v,w)
    D = aa*cc-bb*bb
    SMALL = 1e-12
    sN, sD = D, D
    tN, tD = D, D

    if D < SMALL:
        sN, sD = 0.0, 1.0
        tN, tD = ee, cc
    else:
        sN = bb*ee-cc*dd
        tN = aa*ee-bb*dd
        if sN < 0:
            sN, tN, tD = 0.0, ee, cc
        elif sN > sD:
            sN, tN, tD = sD, ee+bb, cc

    if tN < 0:
        tN = 0.0
        if -dd < 0:
            sN = 0.0
        elif -dd > aa:
            sN = 1.0
        else:
            sN, sD = -dd, aa
    elif tN > tD:
        tN = tD
        if (-dd+bb) < 0:
            sN = 0.0
        elif (-dd+bb) > aa:
            sN = 1.0
        else:
            sN, sD = -dd+bb, aa

    sc = 0.0 if abs(sN) < SMALL else sN/sD
    tc = 0.0 if abs(tN) < SMALL else tN/tD
    return np.linalg.norm(w + sc*u - tc*v)

def audit_candidate(name, points, vertices, faces, centroid_tree, centroids, targets):
    # The candidate files use metres; report all geometric distances in mm.
    points = np.asarray(points, dtype=np.float64)
    closed_gap_mm = np.linalg.norm(points[0]-points[-1])*1000
    if closed_gap_mm > 0.1:
        points = np.vstack([points, points[0]])

    edges = np.diff(points, axis=0)
    edge_lengths = np.linalg.norm(edges, axis=1)*1000
    total_length = edge_lengths.sum()

    # Turn angle: 0 degrees is straight; 180 degrees is a reversal.
    angles = []
    for i in range(1, len(points)-1):
        a, b = points[i]-points[i-1], points[i+1]-points[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 1e-12 and nb > 1e-12:
            cosine = np.clip(np.dot(a,b)/(na*nb), -1, 1)
            angles.append((i, np.degrees(np.arccos(cosine))))
    angle_values = np.array([x[1] for x in angles])

    # Surface distance, using nearest triangle centroids followed by exact
    # point-to-triangle distance among those local candidates.
    samples = sample_polyline(points, 0.002)
    _, face_ids = centroid_tree.query(samples, k=64)
    if face_ids.ndim == 1:
        face_ids = face_ids[:, None]
    tri = vertices[faces[face_ids]]
    surface_d = point_triangle_distances(samples, tri)*1000

    # Target preservation: each optimized target must occur on the contour.
    target_errors = []
    if targets is not None:
        for target in targets:
            target_errors.append(float(np.min(np.linalg.norm(points-target, axis=1))*1000))
    target_errors = np.asarray(target_errors)

    # Nonlocal clearance. Ignore edges within two edge steps around the loop;
    # these are local contour neighborhoods, not independent crossings.
    E = len(edges)
    close_pairs = []
    min_clearance = float("inf")
    for i in range(E):
        for j in range(i+1, E):
            separation = min(j-i, E-(j-i))
            if separation <= 2:
                continue
            d = segment_distance(points[i], points[i+1],
                                 points[j], points[j+1])*1000
            min_clearance = min(min_clearance, d)
            if d < 2.0:
                close_pairs.append((i, j, d))

    summary = {
        "candidate": name,
        "point_count_including_closure_if_added": len(points),
        "closed_gap_mm_before_closure": float(closed_gap_mm),
        "length_mm": float(total_length),
        "edge_length_min_mm": float(edge_lengths.min()),
        "edge_length_median_mm": float(np.median(edge_lengths)),
        "edge_length_max_mm": float(edge_lengths.max()),
        "turn_angle_median_deg": float(np.median(angle_values)),
        "turn_angle_p95_deg": float(np.percentile(angle_values, 95)),
        "turn_angle_max_deg": float(angle_values.max()),
        "turns_over_30_deg": int(np.sum(angle_values > 30)),
        "turns_over_45_deg": int(np.sum(angle_values > 45)),
        "turns_over_90_deg": int(np.sum(angle_values > 90)),
        "turns_over_150_deg": int(np.sum(angle_values > 150)),
        "surface_sample_count": int(len(samples)),
        "surface_distance_mean_mm": float(surface_d.mean()),
        "surface_distance_p95_mm": float(np.percentile(surface_d, 95)),
        "surface_distance_max_mm": float(surface_d.max()),
        "surface_samples_over_0.1mm": int(np.sum(surface_d > 0.1)),
        "surface_samples_over_1mm": int(np.sum(surface_d > 1.0)),
        "target_count": int(len(target_errors)),
        "target_error_mean_mm": float(target_errors.mean()) if len(target_errors) else None,
        "target_error_max_mm": float(target_errors.max()) if len(target_errors) else None,
        "nonlocal_min_clearance_mm": float(min_clearance),
        "nonlocal_pairs_under_2mm": int(len(close_pairs)),
        "nonlocal_pairs_under_0.25mm": int(sum(x[2] < 0.25 for x in close_pairs)),
    }

    with open(OUT / f"{name.lower()}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open(OUT / f"{name.lower()}_turn_angles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_index", "turn_angle_deg"])
        w.writerows(angles)
    with open(OUT / f"{name.lower()}_close_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["edge_i", "edge_j", "clearance_mm"])
        w.writerows(close_pairs)
    with open(OUT / f"{name.lower()}_surface_samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "surface_distance_mm"])
        w.writerows(enumerate(surface_d))
    return summary

data = np.load(V4_FILE)
vertices = data["refined_vertices"].astype(np.float64)
faces = data["refined_faces"].astype(np.int64)
centroids = vertices[faces].mean(axis=1)
centroid_tree = cKDTree(centroids)
targets = np.load(TARGET_FILE).astype(np.float64) if TARGET_FILE.exists() else None

candidates = {
    "V1_SHORTER": np.load(V1_FILE),
    "V2_TANGENT": np.load(V2_FILE),
}
results = []
for name, points in candidates.items():
    print(f"Auditing {name} ...")
    results.append(audit_candidate(
        name, points, vertices, faces, centroid_tree, centroids, targets
    ))

report = {
    "mesh_vertices": int(len(vertices)),
    "mesh_faces": int(len(faces)),
    "surface_method": "2mm contour sampling; nearest 64 face centroids; exact closest point within shortlisted triangles",
    "clearance_method": "finite 3D segment distance; excludes edge pairs within two cyclic edge steps",
    "candidates": results,
}
with open(OUT / "comparative_contour_audit_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n=== COMPARATIVE CONTOUR AUDIT ===")
for r in results:
    print(f"\n{r['candidate']}")
    for key in [
        "length_mm", "turn_angle_median_deg", "turn_angle_p95_deg",
        "turn_angle_max_deg", "turns_over_45_deg", "turns_over_90_deg",
        "turns_over_150_deg", "surface_distance_mean_mm",
        "surface_distance_p95_mm", "surface_distance_max_mm",
        "surface_samples_over_0.1mm", "target_error_mean_mm",
        "target_error_max_mm", "nonlocal_min_clearance_mm",
        "nonlocal_pairs_under_2mm", "nonlocal_pairs_under_0.25mm"
    ]:
        print(f"  {key}: {r[key]}")

print("\nReport folder:", OUT)

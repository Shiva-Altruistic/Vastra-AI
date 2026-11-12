import json
from pathlib import Path
import numpy as np

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

FILES = {
    "V2": ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy",
    "CANDIDATE_81": ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION/candidate_81.npy",
    "GLOBAL_V1": ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/global_contour_refinement_v1.npy",
}

OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CLEARANCE_VERIFICATION"
OUT.mkdir(parents=True, exist_ok=True)

def point_segment_distance(p, a, b):
    ab = b-a
    den = np.dot(ab, ab)
    if den < 1e-24:
        return np.linalg.norm(p-a)
    t = np.clip(np.dot(p-a, ab)/den, 0.0, 1.0)
    return np.linalg.norm(p-(a+t*ab))

def segment_distance(p1, q1, p2, q2):
    # Exact finite-segment minimum: endpoint projections plus
    # the interior/interior solution when it lies within both segments.
    u = q1-p1
    v = q2-p2
    w = p1-p2

    candidates = [
        point_segment_distance(p1, p2, q2),
        point_segment_distance(q1, p2, q2),
        point_segment_distance(p2, p1, q1),
        point_segment_distance(q2, p1, q1),
    ]

    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    den = a*c-b*b

    if a > 1e-24 and c > 1e-24 and den > 1e-20*a*c:
        s = (b*e-c*d)/den
        t = (a*e-b*d)/den
        if 0.0 <= s <= 1.0 and 0.0 <= t <= 1.0:
            candidates.append(np.linalg.norm(w+s*u-t*v))

    return float(min(candidates))

def prepare(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Invalid contour shape: {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError("Contour contains non-finite coordinates.")

    closure_gap = np.linalg.norm(points[0]-points[-1])*1000
    if closure_gap > 0.1:
        points = np.vstack([points, points[0]])
    else:
        points[-1] = points[0]

    return points, float(closure_gap)

def audit(points):
    p, closure_gap = prepare(points)
    edge_count = len(p)-1
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)*1000

    best = (float("inf"), None, None)
    close_pairs = []

    for i in range(edge_count):
        for j in range(i+1, edge_count):
            separation = min(j-i, edge_count-(j-i))
            if separation <= 2:
                continue

            distance = segment_distance(
                p[i], p[i+1], p[j], p[j+1]
            )*1000

            if distance < best[0]:
                best = (distance, i, j)
            if distance < 2.0:
                close_pairs.append({
                    "edge_i": i,
                    "edge_j": j,
                    "clearance_mm": distance,
                })

    return {
        "point_count": len(p),
        "edge_count": edge_count,
        "closure_gap_before_normalization_mm": closure_gap,
        "length_mm": float(lengths.sum()),
        "minimum_edge_length_mm": float(lengths.min()),
        "maximum_edge_length_mm": float(lengths.max()),
        "minimum_nonlocal_clearance_mm": best[0],
        "minimum_clearance_edge_pair": [best[1], best[2]],
        "nonlocal_pairs_under_2mm": len(close_pairs),
        "close_pairs": close_pairs,
        "adjacency_exclusion": "cyclic edge separation <= 2",
        "distance_method": "finite segment endpoint projections plus interior solution",
    }

results = {}
for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)
    print("Checking", name)
    results[name] = audit(np.load(path))

for name, result in results.items():
    print(f"\n{name}")
    for key in [
        "length_mm",
        "closure_gap_before_normalization_mm",
        "minimum_edge_length_mm",
        "minimum_nonlocal_clearance_mm",
        "minimum_clearance_edge_pair",
        "nonlocal_pairs_under_2mm",
    ]:
        print(f"  {key}: {result[key]}")

report_path = OUT / "unified_clearance_report.json"
report_path.write_text(json.dumps(results, indent=2))
print("\nSaved:", report_path)

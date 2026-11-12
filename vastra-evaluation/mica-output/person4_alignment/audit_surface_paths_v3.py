import json
from pathlib import Path
import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment/CONSTRAINED_SURFACE_PATHS_V3")
data = np.load(BASE / "surface_paths_v3.npz")
P = np.asarray(data["route_points"], dtype=np.float64)

if len(P) < 4 or not np.allclose(P[0], P[-1], atol=1e-8):
    raise RuntimeError("Route is not a valid closed polyline.")

def segment_distance(p1, q1, p2, q2):
    # Closest distance between two finite 3D segments.
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2

    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    D = a*c - b*b
    eps = 1e-14

    sN, sD = D, D
    tN, tD = D, D

    if D < eps:
        sN, sD = 0.0, 1.0
        tN, tD = e, c
    else:
        sN = b*e - c*d
        tN = a*e - b*d
        if sN < 0:
            sN = 0.0
            tN, tD = e, c
        elif sN > sD:
            sN = sD
            tN, tD = e + b, c

    if tN < 0:
        tN = 0.0
        if -d < 0:
            sN = 0.0
        elif -d > a:
            sN = sD
        else:
            sN, sD = -d, a
    elif tN > tD:
        tN = tD
        if (-d + b) < 0:
            sN = 0.0
        elif (-d + b) > a:
            sN = sD
        else:
            sN, sD = -d + b, a

    sc = 0.0 if abs(sN) < eps else sN / sD
    tc = 0.0 if abs(tN) < eps else tN / tD

    delta = w + sc*u - tc*v
    return float(np.linalg.norm(delta))

segments = len(P) - 1
lengths = np.linalg.norm(np.diff(P, axis=0), axis=1)

intersections = []
near_contacts = []

for i in range(segments):
    for j in range(i + 1, segments):
        # Ignore neighbouring segments and the closed-loop pair.
        if j == i + 1:
            continue
        if i == 0 and j == segments - 1:
            continue

        distance_mm = segment_distance(
            P[i], P[i+1], P[j], P[j+1]
        ) * 1000.0

        item = {
            "segments": [i, j],
            "distance_mm": round(distance_mm, 6)
        }

        if distance_mm < 0.1:
            intersections.append(item)
        elif distance_mm < 3.0:
            near_contacts.append(item)

# Repeated coordinates excluding intentional final closure.
rounded = np.round(P[:-1], decimals=8)
unique, counts = np.unique(
    rounded, axis=0, return_counts=True
)

repeated = []
for point, count in zip(unique, counts):
    if count > 1:
        indices = np.where(
            np.all(rounded == point, axis=1)
        )[0].tolist()
        repeated.append({
            "route_point_indices": indices,
            "repeat_count": int(count),
            "coordinate_m": point.tolist()
        })

# Turning angles.
turns = []
for i in range(1, len(P)-1):
    a = P[i] - P[i-1]
    b = P[i+1] - P[i]
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-12:
        continue
    cosine = np.clip(np.dot(a, b) / denom, -1.0, 1.0)
    turns.append(float(np.degrees(np.arccos(cosine))))

total_length_mm = float(lengths.sum() * 1000.0)
mica_perimeter_mm = 678.0687823725442

report = {
    "status": "V3_GEOMETRIC_INTEGRITY_AUDIT",
    "units": "millimetres in reported lengths; source coordinates are metres",
    "route": {
        "closed": True,
        "point_count": int(len(P)),
        "segment_count": int(segments),
        "total_length_mm": total_length_mm,
        "mica_perimeter_mm": mica_perimeter_mm,
        "path_to_mica_perimeter_ratio": total_length_mm / mica_perimeter_mm,
        "minimum_segment_length_mm": float(lengths.min() * 1000.0),
        "maximum_segment_length_mm": float(lengths.max() * 1000.0)
    },
    "repeated_coordinates": {
        "count": len(repeated),
        "details": repeated
    },
    "self_intersections": {
        "count": len(intersections),
        "details": intersections
    },
    "near_contacts_below_3mm": {
        "count": len(near_contacts),
        "details": near_contacts
    },
    "curvature": {
        "maximum_turn_degrees": max(turns, default=0.0),
        "mean_turn_degrees": float(np.mean(turns)) if turns else 0.0,
        "turns_over_90_degrees": int(sum(x > 90 for x in turns)),
        "turns_over_135_degrees": int(sum(x > 135 for x in turns))
    },
    "decision": (
        "PASS_GEOMETRIC_SCREEN_ONLY"
        if not intersections and not near_contacts and not repeated
        else "REQUIRES_ROUTE_REVIEW"
    ),
    "limitations": [
        "Geometric integrity does not establish anatomical suitability.",
        "A valid route does not establish a watertight MICA-to-MHR seam.",
        "No geometry was modified."
    ]
}

out = BASE / "surface_path_v3_integrity_report.json"
out.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print("\nSaved:", out)

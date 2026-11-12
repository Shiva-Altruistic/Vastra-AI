import json
from pathlib import Path
import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
SRC = BASE / "CONSTRAINED_SURFACE_PATHS_V2"
OUT = SRC / "surface_path_v2_integrity_report.json"

data = np.load(SRC / "surface_paths_v2.npz")

V = data["refined_vertices"]
anchors = data["anchor_points"]
offsets = data["segment_offsets"]
node_ids = data["segment_node_ids"]
points = np.vstack([V, anchors])

n_vertices = len(V)
n_anchors = len(anchors)

segments = []
foreign_anchor_events = []
degenerate_segments = []

for i in range(n_anchors):
    ids = node_ids[offsets[i]:offsets[i + 1]]
    p = points[ids]

    if len(p) < 2:
        degenerate_segments.append(i)

    foreign = [
        int(x - n_vertices)
        for x in ids
        if x >= n_vertices and x - n_vertices not in (i, (i + 1) % n_anchors)
    ]
    if foreign:
        foreign_anchor_events.append({
            "segment": i,
            "foreign_anchors_traversed": foreign
        })

    segments.append(p)

# Join segments, preserving their ordered endpoints.
route = []
for i, p in enumerate(segments):
    route.extend(p if i == 0 else p[1:])
route = np.asarray(route)

closed = (
    len(route) > 2
    and np.linalg.norm(route[0] - route[-1]) < 1e-8
)

# Check for duplicate consecutive points.
step_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1)
zero_steps = np.where(step_lengths < 1e-9)[0].tolist()

# Segment-to-segment minimum distance in 3D.
def segment_distance(p1, q1, p2, q2):
    u = q1 - p1
    v = q2 - p2
    w = p1 - p2

    a = np.dot(u, u)
    b = np.dot(u, v)
    c = np.dot(v, v)
    d = np.dot(u, w)
    e = np.dot(v, w)
    den = a * c - b * b

    if a < 1e-15 or c < 1e-15:
        return min(
            np.linalg.norm(p1-p2), np.linalg.norm(p1-q2),
            np.linalg.norm(q1-p2), np.linalg.norm(q1-q2)
        )

    if den < 1e-15:
        s = 0.0
        t = np.clip(e / c, 0.0, 1.0)
    else:
        s = np.clip((b*e - c*d) / den, 0.0, 1.0)
        t = np.clip((a*e - b*d) / den, 0.0, 1.0)

    # Refine clamped closest parameters.
    t = np.clip((b*s + e) / c, 0.0, 1.0)
    s = np.clip((b*t - d) / a, 0.0, 1.0)
    t = np.clip((b*s + e) / c, 0.0, 1.0)

    return float(np.linalg.norm((p1 + s*u) - (p2 + t*v)))

route_segments = list(zip(route[:-1], route[1:]))
near_pairs = []
intersection_pairs = []

for i in range(len(route_segments)):
    for j in range(i + 2, len(route_segments)):
        # Ignore the first/last pair because the loop is closed.
        if i == 0 and j == len(route_segments) - 1:
            continue

        d = segment_distance(
            *route_segments[i],
            *route_segments[j]
        )

        if d < 0.001:
            intersection_pairs.append({
                "route_segment_indices": [i, j],
                "distance_mm": d * 1000
            })
        elif d < 0.003:
            near_pairs.append({
                "route_segment_indices": [i, j],
                "distance_mm": d * 1000
            })

# Curvature proxy: angle between successive route edges.
directions = np.diff(route, axis=0)
norms = np.linalg.norm(directions, axis=1)
valid = norms > 1e-12
unit = directions[valid] / norms[valid, None]

angles = []
for i in range(len(unit) - 1):
    dot = np.clip(np.dot(unit[i], unit[i+1]), -1.0, 1.0)
    angles.append(float(np.degrees(np.arccos(dot))))

angles = np.asarray(angles)

report = {
    "status": "V2_ROUTE_INTEGRITY_AUDIT",
    "route": {
        "closed": bool(closed),
        "point_count": int(len(route)),
        "segment_count": int(len(route_segments)),
        "zero_length_steps": zero_steps,
        "total_length_mm": float(step_lengths.sum() * 1000)
    },
    "anchor_order": {
        "expected_anchor_count": int(n_anchors),
        "foreign_anchor_events": foreign_anchor_events,
        "foreign_anchor_event_count": len(foreign_anchor_events)
    },
    "self_intersection": {
        "non_adjacent_intersections": intersection_pairs,
        "intersection_count": len(intersection_pairs),
        "near_pairs_below_3mm": near_pairs,
        "near_pair_count": len(near_pairs)
    },
    "curvature": {
        "maximum_turn_angle_degrees": (
            float(angles.max()) if len(angles) else None
        ),
        "mean_turn_angle_degrees": (
            float(angles.mean()) if len(angles) else None
        ),
        "turns_over_45_degrees": int(np.sum(angles > 45)),
        "turns_over_90_degrees": int(np.sum(angles > 90))
    },
    "degenerate_segments": degenerate_segments,
    "decision": (
        "REJECT_FOR_CUTTING"
        if (
            not closed
            or zero_steps
            or foreign_anchor_events
            or intersection_pairs
            or degenerate_segments
        )
        else "PASS_BASIC_ROUTE_INTEGRITY_ONLY"
    ),
    "limitations": [
        "This is a geometric route audit, not anatomical approval.",
        "Near-pair distances are measured in 3D, not along the surface.",
        "A basic integrity pass does not establish a production-ready seam."
    ]
}

OUT.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
print("\nSaved:", OUT)

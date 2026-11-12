import json
from pathlib import Path

import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
INPUT = BASE / "MHR_CORRESPONDENCE_V1/mhr_surface_correspondence.npz"
OUT = BASE / "MHR_CORRESPONDENCE_V2"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(INPUT)

mica = np.asarray(data["mica_boundary_vertices"], dtype=np.float64)
mhr = np.asarray(data["mhr_closest_points"], dtype=np.float64)
distances = np.asarray(data["distances"], dtype=np.float64)
triangle_ids = np.asarray(data["mhr_closest_triangle_ids"], dtype=np.int64)
adjacency = np.asarray(data["consecutive_triangle_adjacency"], dtype=bool)

if mica.shape != mhr.shape or mica.ndim != 2 or mica.shape[1] != 3:
    raise ValueError(f"Unexpected coordinate shapes: MICA={mica.shape}, MHR={mhr.shape}")

n = len(mica)
if n != 30:
    raise ValueError(f"Expected 30 ordered boundary points, found {n}")

# Closed-loop segment vectors, including the final-to-first segment.
mica_next = np.roll(mica, -1, axis=0)
mhr_next = np.roll(mhr, -1, axis=0)

mica_vectors = mica_next - mica
mhr_vectors = mhr_next - mhr

mica_lengths = np.linalg.norm(mica_vectors, axis=1)
mhr_chord_lengths = np.linalg.norm(mhr_vectors, axis=1)

eps = 1e-12
length_ratios = mhr_chord_lengths / np.maximum(mica_lengths, eps)

# Direction agreement between corresponding MICA and MHR segments.
direction_dots = np.sum(mica_vectors * mhr_vectors, axis=1) / (
    np.maximum(mica_lengths, eps) * np.maximum(mhr_chord_lengths, eps)
)
direction_dots = np.clip(direction_dots, -1.0, 1.0)
direction_angles = np.degrees(np.arccos(direction_dots))

# Turning angles between successive MHR projected segments.
turn_angles = np.full(n, np.nan)
for i in range(n):
    previous = mhr_vectors[(i - 1) % n]
    current = mhr_vectors[i]
    denom = np.linalg.norm(previous) * np.linalg.norm(current)
    if denom > eps:
        dot = np.clip(np.dot(previous, current) / denom, -1.0, 1.0)
        turn_angles[i] = np.degrees(np.arccos(dot))

# Difference between corresponding segment lengths.
segment_length_errors = mhr_chord_lengths - mica_lengths

# Consecutive correspondence displacement.
mhr_displacements = np.linalg.norm(mhr_next - mhr, axis=1)

# Loop closure is explicitly checked against the original first point.
closure_error = float(np.linalg.norm(mhr[-1] - mhr[0]))

def stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {}
    return {
        "min": float(values.min()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max())
    }

segments = []
for i in range(n):
    j = (i + 1) % n
    segments.append({
        "segment": [i, j],
        "mica_length_mm": float(mica_lengths[i] * 1000),
        "mhr_projected_chord_mm": float(mhr_chord_lengths[i] * 1000),
        "length_ratio": float(length_ratios[i]),
        "length_error_mm": float(segment_length_errors[i] * 1000),
        "direction_difference_degrees": float(direction_angles[i]),
        "mhr_turn_angle_degrees": (
            float(turn_angles[i]) if np.isfinite(turn_angles[i]) else None
        ),
        "surface_distance_at_start_mm": float(distances[i] * 1000),
        "surface_distance_at_end_mm": float(distances[j] * 1000),
        "same_or_adjacent_triangle": bool(adjacency[i]),
        "start_triangle": int(triangle_ids[i]),
        "end_triangle": int(triangle_ids[j])
    })

# Flag measurements for review, not automatic acceptance/rejection.
flags = []
for row in segments:
    reasons = []
    if row["length_ratio"] > 2.0:
        reasons.append("MHR projected segment over 2x MICA segment")
    if row["length_ratio"] < 0.5:
        reasons.append("MHR projected segment under half MICA segment")
    if row["direction_difference_degrees"] > 60:
        reasons.append("MICA/MHR segment direction differs by over 60 degrees")
    if row["mhr_turn_angle_degrees"] is not None and row["mhr_turn_angle_degrees"] > 90:
        reasons.append("Sharp turn in projected MHR loop")
    if reasons:
        flags.append({
            "segment": row["segment"],
            "reasons": reasons
        })

report = {
    "status": "CORRESPONDENCE_CONTINUITY_ANALYSIS",
    "point_count": n,
    "mica_perimeter_mm": float(mica_lengths.sum() * 1000),
    "mhr_projected_loop_chord_length_mm": float(mhr_chord_lengths.sum() * 1000),
    "mhr_projected_loop_closure_error_mm": closure_error * 1000,
    "mica_segment_length_mm": stats(mica_lengths * 1000),
    "mhr_projected_segment_length_mm": stats(mhr_chord_lengths * 1000),
    "mhr_to_mica_segment_length_ratio": stats(length_ratios),
    "segment_length_error_mm": stats(segment_length_errors * 1000),
    "segment_direction_difference_degrees": stats(direction_angles),
    "mhr_turn_angle_degrees": stats(turn_angles),
    "mhr_surface_distance_mm": stats(distances * 1000),
    "triangle_adjacency": {
        "adjacent_or_same": int(adjacency.sum()),
        "total": int(n),
        "ratio": float(adjacency.mean())
    },
    "flagged_segment_count": len(flags),
    "flagged_segments": flags,
    "segments": segments,
    "interpretation_limit": (
        "MHR projected segment lengths are straight 3D chords, not surface "
        "geodesic distances. This report diagnoses correspondence ordering "
        "and local jumps; it does not validate an anatomical seam."
    )
}

with open(OUT / "continuity_report.json", "w") as f:
    json.dump(report, f, indent=2)

np.savez_compressed(
    OUT / "continuity_metrics.npz",
    mica_segment_lengths=mica_lengths,
    mhr_projected_segment_lengths=mhr_chord_lengths,
    segment_length_ratios=length_ratios,
    segment_direction_angles=direction_angles,
    mhr_turn_angles=turn_angles,
    segment_length_errors=segment_length_errors,
    flags=np.asarray([len(x["reasons"]) > 0 for x in flags], dtype=bool)
)

print(json.dumps(report, indent=2))
print("\nSaved:")
print(OUT / "continuity_report.json")
print(OUT / "continuity_metrics.npz")

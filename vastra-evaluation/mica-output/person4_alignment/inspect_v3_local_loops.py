import json
from pathlib import Path
import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
V3 = BASE / "CONSTRAINED_SURFACE_PATHS_V3"

data = np.load(V3 / "surface_paths_v3.npz")
P = np.asarray(data["route_points"], dtype=np.float64)
A = np.asarray(data["anchor_points"], dtype=np.float64)
offsets = np.asarray(data["segment_offsets"], dtype=np.int64)

print("Route points:", len(P))
print("Anchor count:", len(A))
print("Stored segment offsets:", offsets.tolist())

# The route is assembled by retaining all points of segment 0,
# then dropping the first point of every subsequent segment.
# Reconstruct the actual route-index ranges from segment lengths.
ranges = []
cursor = 0

for i in range(len(A)):
    j = (i + 1) % len(A)
    start = cursor
    cursor += 1 if i > 0 else 0

    # Find the next anchor in the combined route, preserving order.
    target = A[j]
    candidates = np.linalg.norm(P[cursor:] - target, axis=1)
    if len(candidates) == 0:
        raise RuntimeError("Could not locate next anchor.")

    rel = int(np.argmin(candidates))
    end = cursor + rel

    if candidates[rel] > 1e-7:
        raise RuntimeError(
            f"Anchor {j} not found accurately; distance "
            f"{candidates[rel]*1000:.4f} mm"
        )

    ranges.append({
        "segment": [i, j],
        "start_route_index": start,
        "end_route_index": end
    })
    cursor = end

print("\nREPEATED POINT INVESTIGATION")
for i, j in [(33, 35), (43, 45), (77, 79)]:
    print(f"\nRepeated route indices: {i}, {j}")
    print("A:", P[i].tolist())
    print("Middle:", P[i+1].tolist())
    print("A again:", P[j].tolist())
    print("A-to-middle (mm):", np.linalg.norm(P[i]-P[i+1])*1000)
    print("Middle-to-A (mm):", np.linalg.norm(P[i+1]-P[j])*1000)

    owners = [
        r for r in ranges
        if r["start_route_index"] <= i
        and j <= r["end_route_index"]
    ]
    print("Contained anchor segments:", owners)

print("\nANCHOR-TO-ROUTE DISTANCES")
for k, anchor in enumerate(A):
    d = np.linalg.norm(P-anchor, axis=1)
    idx = int(np.argmin(d))
    print(
        f"Anchor {k:02d}: route index {idx}, "
        f"distance {d[idx]*1000:.6f} mm"
    )

report = {
    "route_point_count": len(P),
    "anchor_count": len(A),
    "stored_offsets": offsets.tolist(),
    "repeated_point_pairs": [[33,35], [43,45], [77,79]],
    "segment_ranges": ranges
}

out = V3 / "v3_local_loop_investigation.json"
out.write_text(json.dumps(report, indent=2))
print("\nSaved:", out)

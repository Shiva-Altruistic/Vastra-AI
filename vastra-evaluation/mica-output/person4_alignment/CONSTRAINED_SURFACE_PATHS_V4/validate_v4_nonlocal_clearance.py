from pathlib import Path
import json
import numpy as np

ROOT = Path(
    "vastra-evaluation/mica-output/person4_alignment/"
    "CONSTRAINED_SURFACE_PATHS_V4"
)

data = np.load(ROOT / "surface_paths_v4.npz")
route = data["route_points"].astype(np.float64)

# Remove the duplicate terminal point for cyclic segment indexing.
if np.linalg.norm(route[0] - route[-1]) < 1e-9:
    points = route[:-1]
else:
    points = route.copy()

N = len(points)
segments = np.stack([points, np.roll(points, -1, axis=0)], axis=1)
lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)

def segment_distance(p1, q1, p2, q2):
    u = q1-p1
    v = q2-p2
    w = p1-p2

    a = np.dot(u,u)
    b = np.dot(u,v)
    c = np.dot(v,v)
    d = np.dot(u,w)
    e = np.dot(v,w)
    den = a*c-b*b

    if a < 1e-20:
        return np.linalg.norm(p1 - np.clip(
            np.dot(p1-p2,v)/max(c,1e-20),0,1
        )*v-p2)

    if c < 1e-20:
        return np.linalg.norm(p2 - np.clip(
            np.dot(p2-p1,u)/max(a,1e-20),0,1
        )*u-p1)

    if abs(den) < 1e-20:
        s = 0.0
        t = np.clip(e/c,0,1)
    else:
        s = np.clip((b*e-c*d)/den,0,1)
        t = (b*s+e)/c

        if t < 0:
            t = 0.0
            s = np.clip(-d/a,0,1)
        elif t > 1:
            t = 1.0
            s = np.clip((b-d)/a,0,1)

    return float(np.linalg.norm((p1+s*u)-(p2+t*v)))

def cyclic_separation(i,j,n):
    d = abs(i-j)
    return min(d,n-d)

results = []
excluded = 0

print("Route points:", N)
print("Route segments:", N)
print("Excluding segment pairs with cyclic index separation <= 3.")
print("Checking all remaining segment pairs...")

for i in range(N):
    for j in range(i+1,N):
        separation = cyclic_separation(i,j,N)

        if separation <= 3:
            excluded += 1
            continue

        d = segment_distance(
            segments[i,0],segments[i,1],
            segments[j,0],segments[j,1]
        )

        results.append({
            "segment_a":i,
            "segment_b":j,
            "cyclic_index_separation":separation,
            "distance_mm":d*1000
        })

results.sort(key=lambda x:x["distance_mm"])

thresholds = [1,2,3,5]
counts = {
    f"below_{t}mm":sum(r["distance_mm"] < t for r in results)
    for t in thresholds
}

closest = results[:30]

print("\n========== NON-LOCAL CLEARANCE ==========")
print("Pairs excluded as local neighbors:",excluded)
print("Non-local pairs tested:",len(results))

for t in thresholds:
    print(f"Pairs below {t} mm:",counts[f"below_{t}mm"])

print("\nClosest 30 non-local segment pairs:")
for r in closest:
    print(
        f"Segments {r['segment_a']:3d} / {r['segment_b']:3d} | "
        f"separation={r['cyclic_index_separation']:2d} | "
        f"distance={r['distance_mm']:.4f} mm"
    )

minimum = results[0] if results else None

report = {
    "validation": "V4_NONLOCAL_SEGMENT_CLEARANCE",
    "route_point_count":int(N),
    "local_neighbor_exclusion": {
        "cyclic_index_separation_lte":3,
        "excluded_pair_count":int(excluded)
    },
    "nonlocal_pair_count":int(len(results)),
    "clearance_counts":counts,
    "minimum_nonlocal_clearance_mm":(
        float(minimum["distance_mm"]) if minimum else None
    ),
    "minimum_pair":minimum,
    "closest_30_pairs":closest,
    "interpretation":(
        "This is a geometric segment-clearance screen, not proof of "
        "anatomical seam suitability or a full mesh-intersection test."
    )
}

path = ROOT / "v4_nonlocal_clearance_report.json"
path.write_text(json.dumps(report,indent=2))

print("\nSaved:",path)
print("Original V4 route and Person 4 geometry were not modified.")

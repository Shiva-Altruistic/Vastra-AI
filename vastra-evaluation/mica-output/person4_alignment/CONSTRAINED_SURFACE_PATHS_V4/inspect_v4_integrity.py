from pathlib import Path
import json
import numpy as np

ROOT = Path("vastra-evaluation/mica-output/person4_alignment/CONSTRAINED_SURFACE_PATHS_V4")
data = np.load(ROOT / "surface_paths_v4.npz")
route = data["route_points"].astype(float)
anchors = data["anchors"].astype(float)

print("Route shape:", route.shape)
print("Anchor count:", len(anchors))
print("Start/end distance (mm):", np.linalg.norm(route[0]-route[-1])*1000)

# Find repeated coordinates.
seen = {}
duplicates = []
for i, p in enumerate(np.round(route, 9)):
    key = tuple(p)
    if key in seen:
        duplicates.append((seen[key], i))
    else:
        seen[key] = i

print("\nRepeated coordinate pairs:")
for a, b in duplicates:
    print(
        f"  indices {a}, {b}; "
        f"distance from route start/end: "
        f"{np.linalg.norm(route[a]-route[b])*1000:.6f} mm"
    )

# Verify anchors appear in their original order.
anchor_indices = []
cursor = 0
for i, anchor in enumerate(anchors):
    matches = [
        k for k in range(cursor, len(route))
        if np.linalg.norm(route[k]-anchor) < 1e-7
    ]
    if not matches:
        print("ANCHOR ORDER FAILURE:", i)
        break
    anchor_indices.append(matches[0])
    cursor = matches[0] + 1

print("\nAnchor order preserved:", len(anchor_indices) == len(anchors))
print("Anchor route indices:", anchor_indices)

# Segment distance for non-adjacent route segments.
def point_segment_distance(p, a, b):
    ab = b-a
    den = np.dot(ab, ab)
    if den < 1e-20:
        return np.linalg.norm(p-a)
    t = np.clip(np.dot(p-a, ab)/den, 0.0, 1.0)
    return np.linalg.norm(p-(a+t*ab))

def segment_distance(p1, q1, p2, q2):
    u, v, w = q1-p1, q2-p2, p1-p2
    a, b, c = np.dot(u,u), np.dot(u,v), np.dot(v,v)
    d, e = np.dot(u,w), np.dot(v,w)
    D = a*c-b*b
    if a < 1e-20 or c < 1e-20:
        return min(
            point_segment_distance(p1,p2,q2),
            point_segment_distance(p2,p1,q1)
        )
    if abs(D) < 1e-20:
        s = 0.0
        t = np.clip(e/c,0.0,1.0)
    else:
        s = np.clip((b*e-c*d)/D,0.0,1.0)
        t = (b*s+e)/c
        if t < 0:
            t = 0.0
            s = np.clip(-d/a,0.0,1.0)
        elif t > 1:
            t = 1.0
            s = np.clip((b-d)/a,0.0,1.0)
    return np.linalg.norm((p1+s*u)-(p2+t*v))

contacts = []
n = len(route)-1
for i in range(n):
    for j in range(i+2,n):
        # First and last segments are adjacent through loop closure.
        if i == 0 and j == n-1:
            continue
        d = segment_distance(route[i],route[i+1],route[j],route[j+1])
        if d < 0.003:
            contacts.append((i,j,d*1000))

print("\nNon-adjacent segment contacts below 3 mm:", len(contacts))
for i,j,d in sorted(contacts,key=lambda x:x[2])[:30]:
    print(f"  segments {i} and {j}: {d:.3f} mm")

# Turn-angle report.
vectors = np.diff(route,axis=0)
lengths = np.linalg.norm(vectors,axis=1)
valid = vectors[lengths > 1e-10] / lengths[lengths > 1e-10,None]
turns = []
for i in range(len(valid)-1):
    angle = np.degrees(np.arccos(np.clip(np.dot(valid[i],valid[i+1]),-1,1)))
    if angle > 90:
        turns.append((i,float(angle)))

print("\nTurns greater than 90 degrees:", len(turns))
for i,a in turns:
    print(f"  route segment transition {i}: {a:.2f} degrees")

report = {
    "route_point_count": int(len(route)),
    "start_end_distance_mm": float(np.linalg.norm(route[0]-route[-1])*1000),
    "duplicate_pairs": [[int(a),int(b)] for a,b in duplicates],
    "anchor_order_preserved": len(anchor_indices) == len(anchors),
    "anchor_route_indices": anchor_indices,
    "near_contact_count_below_3mm": len(contacts),
    "near_contacts": [
        {"segment_a":int(i),"segment_b":int(j),"distance_mm":float(d)}
        for i,j,d in contacts
    ],
    "turns_over_90_degrees": len(turns),
    "sharp_turns": [
        {"transition":int(i),"angle_degrees":float(a)}
        for i,a in turns
    ]
}
(ROOT/"v4_integrity_diagnostic.json").write_text(json.dumps(report,indent=2))
print("\nSaved:", ROOT/"v4_integrity_diagnostic.json")

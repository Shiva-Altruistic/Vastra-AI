import json
import itertools
from pathlib import Path
import numpy as np

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V2 = np.load(ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy")
V1 = np.load(ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/global_contour_refinement_v1.npy")

OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION"
OUT.mkdir(parents=True, exist_ok=True)

CHANGED = [42, 81, 100]

def angle_values(p):
    result = []
    for i in range(1, len(p)-1):
        a = p[i]-p[i-1]
        b = p[i+1]-p[i]
        den = np.linalg.norm(a)*np.linalg.norm(b)
        if den > 1e-15:
            result.append(np.degrees(np.arccos(
                np.clip(np.dot(a,b)/den, -1, 1)
            )))
    return np.asarray(result)

def segdist(p1, q1, p2, q2):
    u, v, w = q1-p1, q2-p2, p1-p2
    aa, bb, cc = np.dot(u,u), np.dot(u,v), np.dot(v,v)
    dd, ee = np.dot(u,w), np.dot(v,w)
    D = aa*cc-bb*bb
    small = 1e-12
    if D < small:
        sN, sD, tN, tD = 0., 1., ee, cc
    else:
        sN, tN = bb*ee-cc*dd, aa*ee-bb*dd
        sD = tD = D
        if sN < 0:
            sN, tN, tD = 0., ee, cc
        elif sN > sD:
            sN, tN, tD = sD, ee+bb, cc
    if tN < 0:
        tN = 0.
        if -dd < 0: sN, sD = 0., 1.
        elif -dd > aa: sN, sD = 1., 1.
        else: sN, sD = -dd, aa
    elif tN > tD:
        tN = tD
        if -dd+bb < 0: sN, sD = 0., 1.
        elif -dd+bb > aa: sN, sD = 1., 1.
        else: sN, sD = -dd+bb, aa
    sc = 0. if abs(sN)<small else sN/sD
    tc = 0. if abs(tN)<small else tN/tD
    return np.linalg.norm(w+sc*u-tc*v)

def clearance(p):
    E = len(p)-1
    best = (float("inf"), None, None)
    for i in range(E):
        for j in range(i+1, E):
            sep = min(j-i, E-(j-i))
            if sep <= 2:
                continue
            d = segdist(p[i], p[i+1], p[j], p[j+1])*1000
            if d < best[0]:
                best = (d, i, j)
    return best

def metrics(p):
    a = angle_values(p)
    c, ei, ej = clearance(p)
    return {
        "length_mm": float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()*1000),
        "turn_p95_deg": float(np.percentile(a,95)),
        "turn_max_deg": float(a.max()),
        "turns_over_90": int(np.sum(a>90)),
        "turns_over_120": int(np.sum(a>120)),
        "clearance_mm": float(c),
        "clearance_edge_pair": [int(ei), int(ej)]
    }

rows = []
for bits in itertools.product([0,1], repeat=3):
    p = V2.copy()
    retained = []
    for idx, keep in zip(CHANGED, bits):
        if keep:
            p[idx] = V1[idx]
            retained.append(idx)

    m = metrics(p)
    m["retained_points"] = retained
    m["candidate"] = "V2_BASE" if not retained else "_".join(map(str,retained))
    rows.append(m)
    np.save(OUT / f"candidate_{m['candidate']}.npy", p)

rows.sort(key=lambda r: (
    r["turns_over_90"],
    r["turn_max_deg"],
    -r["clearance_mm"]
))

(OUT / "ablation_results.json").write_text(json.dumps(rows,indent=2))

print("\nABLATION RESULTS")
for r in rows:
    print(
        f"{r['candidate']:18s} "
        f"length={r['length_mm']:.2f} "
        f"P95={r['turn_p95_deg']:.2f} "
        f"max={r['turn_max_deg']:.2f} "
        f">90={r['turns_over_90']} "
        f">120={r['turns_over_120']} "
        f"clearance={r['clearance_mm']:.2f}mm "
        f"pair={r['clearance_edge_pair']}"
    )

print("\nSaved:", OUT)

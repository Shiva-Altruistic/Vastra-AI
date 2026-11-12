import json
import numpy as np
import pandas as pd
import trimesh

from pathlib import Path
from scipy.optimize import minimize

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

with np.load(ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz") as z:
    route = z["route_points"].astype(float)
    anchors = z["anchors"].astype(float)

boundary = np.load(
    ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
)

mica = trimesh.load(
    ROOT / "mica_head_person4_fresh_aligned.obj",
    force="mesh", process=False
)
source = np.asarray(mica.vertices)[boundary]

N = len(anchors)
P = route[:-1].copy()

if N != 30 or len(boundary) != N:
    raise RuntimeError("Expected 30 boundary points")

if np.linalg.norm(route[0] - route[-1]) > 1e-8:
    raise RuntimeError("Route is not closed")

# Arc-length parameterization.
edge = np.roll(P, -1, axis=0) - P
seg = np.linalg.norm(edge, axis=1)
cum = np.r_[0.0, np.cumsum(seg)]
L = float(cum[-1])

# Recover original anchor positions from route samples.
tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(route)
dist, indices = tree.query(anchors)

if np.max(dist) > 1e-7:
    raise RuntimeError("Anchors do not match the stored route")

indices[indices == len(route)-1] = 0
s0 = cum[indices]

# Rotate the cyclic parameterization so anchor 0 is the origin.
# This does not change the physical contour.
order = np.argsort(np.mod(s0, L))
if not np.array_equal(order, np.r_[0, np.arange(1, N)]):
    raise RuntimeError("Anchor order is not cyclic from anchor 0")

s0 = np.mod(s0 - s0[0], L)

if np.any(np.diff(s0) <= 0):
    raise RuntimeError("Invalid cyclic anchor ordering")

# Original boundary segment lengths in mm.
source_lengths = np.linalg.norm(
    np.roll(source, -1, axis=0) - source, axis=1
) * 1000

# Interpolate positions on the closed route.
def route_at(s):
    s = np.mod(s, L)
    idx = np.searchsorted(cum, s, side="right") - 1
    idx = np.clip(idx, 0, len(P)-1)
    t = (s-cum[idx]) / np.maximum(seg[idx], 1e-12)
    return P[idx]*(1-t[:, None]) + P[(idx+1) % len(P)]*t[:, None]

# Movement bounds based on original neighboring anchor spacing.
gaps = np.diff(np.r_[s0, L])
prev_gaps = np.roll(gaps, 1)
max_shift = np.minimum(0.5*np.minimum(gaps, prev_gaps), 12.0)

# Variables are all positions except the fixed cyclic origin.
def objective(x):
    s = np.r_[0.0, x]
    Q = route_at(s)
    qlen = np.linalg.norm(np.roll(Q, -1, axis=0)-Q, axis=1)*1000

    stretch_error = (qlen-source_lengths)/np.maximum(source_lengths, 1e-6)
    movement_error = (s[1:]-s0[1:])*1000/np.maximum(max_shift[1:]*1000, 1.0)

    return np.sum(stretch_error**2) + 0.2*np.sum(movement_error**2)

bounds = [
    (max(0.0, s0[i]-max_shift[i]),
     min(L, s0[i]+max_shift[i]))
    for i in range(1, N)
]

# Enforce strict ordering and closing gap.
constraints = []
minimum_gap = 0.002  # metres

for i in range(N-1):
    if i == 0:
        constraints.append({
            "type": "ineq",
            "fun": lambda x: x[0]-minimum_gap
        })
    else:
        constraints.append({
            "type": "ineq",
            "fun": lambda x, j=i: x[j]-x[j-1]-minimum_gap
        })

constraints.append({
    "type": "ineq",
    "fun": lambda x: L-x[-1]-minimum_gap
})

# Check feasibility of initial state before optimization.
x0 = s0[1:].copy()

for i in range(N-1):
    if x0[i] <= (x0[i-1] if i > 0 else 0):
        raise RuntimeError("Initial ordering infeasible")

if L-x0[-1] <= minimum_gap:
    raise RuntimeError("Initial closing gap infeasible")

result = minimize(
    objective,
    x0,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 3000, "ftol": 1e-10, "disp": True}
)

if not result.success:
    raise RuntimeError(
        f"Optimization failed: {result.message}; "
        f"initial objective={objective(x0):.8f}"
    )

s_opt = np.r_[0.0, result.x]
Q = route_at(s_opt)

target_lengths = np.linalg.norm(
    np.roll(Q, -1, axis=0)-Q, axis=1
)*1000

ratios = target_lengths / np.maximum(source_lengths, 1e-9)
shift = (s_opt-s0)*1000

report = {
    "success": bool(result.success),
    "message": str(result.message),
    "objective": float(result.fun),
    "route_length_mm": float(L*1000),
    "source_perimeter_mm": float(source_lengths.sum()),
    "optimized_target_perimeter_mm": float(target_lengths.sum()),
    "segment_stretch_ratio": {
        "min": float(ratios.min()),
        "median": float(np.median(ratios)),
        "max": float(ratios.max()),
        "over_1_25": int(np.sum(ratios>1.25)),
        "under_0_75": int(np.sum(ratios<0.75)),
        "within_0_80_1_25": int(np.sum((ratios>=0.8)&(ratios<=1.25)))
    },
    "route_shift_mm": {
        "mean_absolute": float(np.mean(np.abs(shift))),
        "maximum_absolute": float(np.max(np.abs(shift)))
    },
    "anatomical_seam_confirmed": False
}

pd.DataFrame({
    "boundary_index": np.arange(N),
    "mica_vertex_id": boundary,
    "source_segment_mm": source_lengths,
    "optimized_target_segment_mm": target_lengths,
    "stretch_ratio": ratios,
    "route_shift_mm": shift,
    "target_x": Q[:,0],
    "target_y": Q[:,1],
    "target_z": Q[:,2]
}).to_csv(OUT/"optimized_boundary_correspondence.csv", index=False)

np.save(OUT/"optimized_30_targets.npy", Q)
np.save(OUT/"optimized_route_positions_mm.npy", s_opt*1000)

(OUT/"optimization_report.json").write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print("\nLargest segment stretch ratios:")
print(pd.DataFrame({
    "index": np.arange(N),
    "stretch": ratios,
    "source_mm": source_lengths,
    "target_mm": target_lengths
}).nlargest(10, "stretch").to_string(index=False))

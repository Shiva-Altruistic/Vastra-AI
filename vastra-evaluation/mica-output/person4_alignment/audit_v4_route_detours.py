import csv
import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4" / "surface_paths_v4.npz"
OPT = ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
MICA_OBJ = ROOT / "mica_head_person4_fresh_aligned.obj"
BOUNDARY = ROOT / "BOUNDARY_RECOVERY_V1" / "mica_lower_boundary_ordered_indices.npy"

OUT = ROOT / "MICA_MHR_CONTINUOUS_CONTOUR_V1" / "ROUTE_DETOUR_AUDIT"
OUT.mkdir(parents=True, exist_ok=True)


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return path


for p in [
    V4,
    OPT / "optimized_route_positions_mm.npy",
    OPT / "optimized_30_targets.npy",
    MICA_OBJ,
    BOUNDARY,
]:
    require_file(p)

# Load the original V4 route.
data = np.load(V4)
if "route_points" not in data:
    raise KeyError(f"'route_points' missing. Available keys: {list(data.keys())}")

route = np.asarray(data["route_points"], dtype=np.float64)
if route.ndim != 2 or route.shape[1] != 3 or len(route) < 3:
    raise ValueError(f"Unexpected route_points shape: {route.shape}")

# V4 is a closed route: include the final-to-first segment.
route_edges = np.linalg.norm(np.roll(route, -1, axis=0) - route, axis=1)
route_length = float(route_edges.sum()) * 1000.0

# Load optimized cyclic positions and their corresponding target points.
s = np.asarray(
    np.load(OPT / "optimized_route_positions_mm.npy"),
    dtype=np.float64,
).reshape(-1)

targets = np.asarray(
    np.load(OPT / "optimized_30_targets.npy") * 1000.0,
    dtype=np.float64,
)

if targets.shape != (len(s), 3):
    raise ValueError(
        f"Target/position mismatch: positions={s.shape}, targets={targets.shape}"
    )

if len(s) != 30:
    raise ValueError(f"Expected 30 optimized positions, got {len(s)}")

if np.any(np.diff(s) < -1e-6):
    raise ValueError(
        "Optimized route positions are not monotonically increasing. "
        "Do not sort them automatically; inspect the optimizer output."
    )

if s[0] < -1e-5 or s[-1] > route_length + 1e-3:
    raise ValueError(
        f"Route positions outside route length: "
        f"min={s.min():.6f}, max={s.max():.6f}, L={route_length:.6f}"
    )

# Load original MICA mesh and ordered lower boundary.
mesh = trimesh.load(MICA_OBJ, process=False, force="mesh")
mica_vertices = np.asarray(mesh.vertices, dtype=np.float64)
boundary_ids = np.asarray(np.load(BOUNDARY), dtype=np.int64).reshape(-1)

if len(boundary_ids) != 30:
    raise ValueError(f"Expected 30 boundary vertices, got {len(boundary_ids)}")

if boundary_ids.min() < 0 or boundary_ids.max() >= len(mica_vertices):
    raise IndexError("Boundary vertex indices are outside the MICA mesh.")

source_boundary = mica_vertices[boundary_ids] * 1000.0

rows = []
for i in range(30):
    j = (i + 1) % 30

    source_edge = float(np.linalg.norm(source_boundary[j] - source_boundary[i]))
    target_chord = float(np.linalg.norm(targets[j] - targets[i]))

    if j > i:
        surface_arc = float(s[j] - s[i])
    else:
        surface_arc = float(route_length - s[i] + s[j])

    detour_ratio = surface_arc / max(target_chord, 1e-9)
    source_to_chord = target_chord / max(source_edge, 1e-9)
    source_to_arc = surface_arc / max(source_edge, 1e-9)

    rows.append({
        "boundary_index": i,
        "next_boundary_index": j,
        "source_mica_edge_mm": source_edge,
        "mhr_target_chord_mm": target_chord,
        "mhr_surface_arc_mm": surface_arc,
        "surface_detour_ratio": detour_ratio,
        "target_chord_vs_mica_ratio": source_to_chord,
        "surface_arc_vs_mica_ratio": source_to_arc,
        "extra_detour_mm": surface_arc - target_chord,
    })

csv_path = OUT / "v4_route_detour_by_segment.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

source_total = sum(r["source_mica_edge_mm"] for r in rows)
chord_total = sum(r["mhr_target_chord_mm"] for r in rows)
arc_total = sum(r["mhr_surface_arc_mm"] for r in rows)
detour_total = arc_total - chord_total

detours = [r["surface_detour_ratio"] for r in rows]
stretch = [r["surface_arc_vs_mica_ratio"] for r in rows]
chord_stretch = [r["target_chord_vs_mica_ratio"] for r in rows]

report = {
    "route_point_count": int(len(route)),
    "route_length_mm": route_length,
    "source_mica_perimeter_mm": source_total,
    "target_chord_perimeter_mm": chord_total,
    "surface_arc_perimeter_mm": arc_total,
    "total_surface_detour_mm": detour_total,
    "surface_arc_over_chord_ratio": arc_total / max(chord_total, 1e-9),
    "surface_arc_over_mica_ratio": arc_total / max(source_total, 1e-9),
    "target_chord_over_mica_ratio": chord_total / max(source_total, 1e-9),
    "detour_ratio_stats": {
        "min": float(np.min(detours)),
        "median": float(np.median(detours)),
        "max": float(np.max(detours)),
        "segments_over_1_10": int(np.sum(np.array(detours) > 1.10)),
        "segments_over_1_25": int(np.sum(np.array(detours) > 1.25)),
    },
    "chord_vs_mica_ratio_stats": {
        "min": float(np.min(chord_stretch)),
        "median": float(np.median(chord_stretch)),
        "max": float(np.max(chord_stretch)),
    },
    "surface_arc_vs_mica_ratio_stats": {
        "min": float(np.min(stretch)),
        "median": float(np.median(stretch)),
        "max": float(np.max(stretch)),
        "segments_over_1_25": int(np.sum(np.array(stretch) > 1.25)),
    },
    "largest_detours": sorted(
        rows, key=lambda r: r["surface_detour_ratio"], reverse=True
    )[:10],
    "largest_mica_to_surface_stretches": sorted(
        rows, key=lambda r: r["surface_arc_vs_mica_ratio"], reverse=True
    )[:10],
    "interpretation_guide": {
        "high_detour_and_reasonable_chord": (
            "The existing surface route is taking an unnecessarily long path "
            "between targets."
        ),
        "low_detour_but_high_chord_vs_mica": (
            "The target correspondence itself is too spread out; changing the "
            "route alone will not solve the mismatch."
        ),
        "high_both": (
            "Both target placement and route geometry contribute to the mismatch."
        ),
    },
}

report_path = OUT / "v4_route_detour_report.json"
report_path.write_text(json.dumps(report, indent=2))

print("\nV4 ROUTE DETOUR AUDIT")
print(json.dumps({
    "route_length_mm": route_length,
    "source_mica_perimeter_mm": source_total,
    "target_chord_perimeter_mm": chord_total,
    "surface_arc_perimeter_mm": arc_total,
    "total_surface_detour_mm": detour_total,
    "arc_over_chord_ratio": report["surface_arc_over_chord_ratio"],
    "arc_over_mica_ratio": report["surface_arc_over_mica_ratio"],
    "chord_over_mica_ratio": report["target_chord_over_mica_ratio"],
    "detour_ratio_stats": report["detour_ratio_stats"],
    "chord_vs_mica_ratio_stats": report["chord_vs_mica_ratio_stats"],
    "surface_arc_vs_mica_ratio_stats": report["surface_arc_vs_mica_ratio_stats"],
}, indent=2))

print("\nTOP 10 DETOURS")
for r in report["largest_detours"]:
    print(
        f"segment {r['boundary_index']:02d}: "
        f"chord={r['mhr_target_chord_mm']:.2f} mm, "
        f"surface={r['mhr_surface_arc_mm']:.2f} mm, "
        f"detour={r['surface_detour_ratio']:.3f}x, "
        f"MICA={r['source_mica_edge_mm']:.2f} mm"
    )

print(f"\nCSV: {csv_path}")
print(f"REPORT: {report_path}")

import json
import csv
import numpy as np
from pathlib import Path
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
BASE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
OUT = BASE / "CUT_SIMULATION_V1/BOUNDARY_CORRESPONDENCE_V1"

MM = 1000.0

mica_path = list(Path("vastra-evaluation/mica-output").rglob(
    "mica_head_person4_fresh_aligned.obj"
))[0]
boundary_path = list(Path("vastra-evaluation/mica-output").rglob(
    "mica_lower_boundary_ordered_indices.npy"
))[0]

mica = trimesh.load(mica_path, force="mesh", process=False)
mica_v = np.asarray(mica.vertices, dtype=float)
mica_f = np.asarray(mica.faces, dtype=int)

boundary_ids = np.load(boundary_path).astype(int)
mica_boundary = mica_v[boundary_ids]

targets = np.load(
    ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"
).astype(float)

mesh_data = np.load(
    ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
)
mhr_v = mesh_data["refined_vertices"].astype(float)
mhr_f = mesh_data["refined_faces"].astype(int)

audit = json.loads((
    BASE / "CUT_FEASIBILITY_V1/candidate81_cut_feasibility_report.json"
).read_text())

target_indices = [
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
]

rows = []

for i, point_index in enumerate(target_indices):
    info = audit["target_faces"][str(point_index)]
    fid = int(info["face_id"])

    tri = mhr_v[mhr_f[fid]]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    normal /= max(np.linalg.norm(normal), 1e-15)

    delta = targets[i] - mica_boundary[i]
    signed = float(np.dot(delta, normal))

    # MICA boundary tangent and local MHR face normal.
    tangent = (
        mica_boundary[(i + 1) % 30] -
        mica_boundary[(i - 1) % 30]
    )
    tangent /= max(np.linalg.norm(tangent), 1e-15)

    rows.append({
        "target_id": i,
        "point_index": point_index,
        "signed_normal_mm": signed * MM,
        "normal_abs_mm": abs(signed) * MM,
        "total_displacement_mm": np.linalg.norm(delta) * MM,
        "normal_x": normal[0],
        "normal_y": normal[1],
        "normal_z": normal[2],
        "mica_boundary_x": mica_boundary[i, 0],
        "mica_boundary_y": mica_boundary[i, 1],
        "mica_boundary_z": mica_boundary[i, 2],
        "target_x": targets[i, 0],
        "target_y": targets[i, 1],
        "target_z": targets[i, 2],
    })

signed = np.array([r["signed_normal_mm"] for r in rows])
absolute = np.abs(signed)

report = {
    "stage": "Signed surface offset diagnostic V1",
    "signed_normal_displacement_mm": {
        "mean": float(signed.mean()),
        "median": float(np.median(signed)),
        "min": float(signed.min()),
        "max": float(signed.max()),
        "positive_count": int(np.sum(signed > 0)),
        "negative_count": int(np.sum(signed < 0)),
    },
    "absolute_normal_displacement_mm": {
        "mean": float(absolute.mean()),
        "median": float(np.median(absolute)),
        "p95": float(np.percentile(absolute, 95)),
        "max": float(absolute.max()),
    },
    "same_side_consistency": float(
        max(np.mean(signed > 0), np.mean(signed < 0))
    ),
    "largest_offsets": sorted(
        rows, key=lambda r: r["normal_abs_mm"], reverse=True
    )[:10],
    "limitations": [
        "Sign depends on MHR face winding.",
        "This does not establish which surface is anatomically correct.",
        "No alignment or mesh geometry is modified."
    ]
}

(OUT / "signed_surface_offset_v1.json").write_text(
    json.dumps(report, indent=2)
)

with (OUT / "signed_surface_offset_v1.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("\n========== SIGNED SURFACE OFFSET ==========")
for k, v in report["signed_normal_displacement_mm"].items():
    print(f"{k}: {v}")

print("\nAbsolute normal offset:")
for k, v in report["absolute_normal_displacement_mm"].items():
    print(f"{k}: {v}")

print("\nSame-side consistency:", report["same_side_consistency"])

print("\nLargest offsets:")
for r in report["largest_offsets"]:
    print(
        f"Target {r['target_id']:2d}: "
        f"signed={r['signed_normal_mm']:8.3f} mm | "
        f"absolute={r['normal_abs_mm']:8.3f} mm"
    )

print("\nReport:", OUT / "signed_surface_offset_v1.json")

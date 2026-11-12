import csv
import json
import numpy as np
from pathlib import Path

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

import trimesh

mica = trimesh.load(mica_path, force="mesh", process=False)
mica_vertices = np.asarray(mica.vertices, dtype=float)
mica_ids = np.load(boundary_path).astype(int)
mica_boundary = mica_vertices[mica_ids]

targets = np.load(
    ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1/optimized_30_targets.npy"
).astype(float)

mesh_data = np.load(
    ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
)
mhr_vertices = mesh_data["refined_vertices"].astype(float)
mhr_faces = mesh_data["refined_faces"].astype(int)

audit_path = BASE / "CUT_FEASIBILITY_V1/candidate81_cut_feasibility_report.json"
audit = json.loads(audit_path.read_text())

target_indices = [
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
]

if len(mica_boundary) != 30 or len(targets) != 30:
    raise ValueError("Expected exactly 30 paired boundary points.")

rows = []

for i in range(30):
    mica_p = mica_boundary[i]
    target_p = targets[i]

    # Displacement from MICA boundary to MHR target.
    delta = target_p - mica_p
    distance = np.linalg.norm(delta)

    # MHR triangle normal at this target.
    info = audit["target_faces"][str(target_indices[i])]
    face_id = int(info["face_id"])
    tri = mhr_vertices[mhr_faces[face_id]]

    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    normal_len = np.linalg.norm(normal)

    if normal_len < 1e-12:
        raise ValueError(f"Degenerate target face at target {i}")

    normal /= normal_len

    signed_normal = float(np.dot(delta, normal))
    normal_distance = abs(signed_normal)

    tangential = delta - signed_normal * normal
    tangential_distance = np.linalg.norm(tangential)

    # Local tangent directions from adjacent boundary points.
    mica_tangent = (
        mica_boundary[(i + 1) % 30] -
        mica_boundary[(i - 1) % 30]
    )
    target_tangent = (
        targets[(i + 1) % 30] -
        targets[(i - 1) % 30]
    )

    mica_tangent /= max(np.linalg.norm(mica_tangent), 1e-12)
    target_tangent /= max(np.linalg.norm(target_tangent), 1e-12)

    tangent_dot = float(np.clip(
        np.dot(mica_tangent, target_tangent), -1.0, 1.0
    ))
    tangent_angle = float(np.degrees(np.arccos(tangent_dot)))

    rows.append({
        "target_id": i,
        "contour_point_index": target_indices[i],
        "distance_mm": distance * MM,
        "signed_normal_displacement_mm": signed_normal * MM,
        "absolute_normal_displacement_mm": normal_distance * MM,
        "tangential_displacement_mm": tangential_distance * MM,
        "normal_fraction": normal_distance / max(distance, 1e-12),
        "tangential_fraction": tangential_distance / max(distance, 1e-12),
        "boundary_tangent_angle_deg": tangent_angle,
        "mica_x": mica_p[0],
        "mica_y": mica_p[1],
        "mica_z": mica_p[2],
        "target_x": target_p[0],
        "target_y": target_p[1],
        "target_z": target_p[2],
        "displacement_x_mm": delta[0] * MM,
        "displacement_y_mm": delta[1] * MM,
        "displacement_z_mm": delta[2] * MM,
    })

with (OUT / "boundary_displacement_vectors_v1.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

def summarize(key):
    values = np.array([r[key] for r in rows], dtype=float)
    return {
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }

report = {
    "stage": "Boundary displacement direction diagnostic V1",
    "normal_displacement_mm": summarize("absolute_normal_displacement_mm"),
    "tangential_displacement_mm": summarize("tangential_displacement_mm"),
    "normal_fraction": summarize("normal_fraction"),
    "tangential_fraction": summarize("tangential_fraction"),
    "boundary_tangent_angle_deg": summarize("boundary_tangent_angle_deg"),
    "largest_displacements": sorted(
        rows, key=lambda r: r["distance_mm"], reverse=True
    )[:10],
    "limitations": [
        "MHR face normals are used as local reference directions.",
        "Normal sign depends on triangle winding.",
        "This is a diagnostic, not a deformation recommendation.",
        "No geometry is modified."
    ]
}

(OUT / "boundary_displacement_diagnostic_v1.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== DISPLACEMENT DIRECTION DIAGNOSTIC ==========")

for label, key in [
    ("Normal displacement (mm)", "absolute_normal_displacement_mm"),
    ("Tangential displacement (mm)", "tangential_displacement_mm"),
    ("Normal fraction", "normal_fraction"),
    ("Tangential fraction", "tangential_fraction"),
    ("Boundary tangent angle (degrees)", "boundary_tangent_angle_deg"),
]:
    s = summarize(key)
    print(
        f"\n{label}: "
        f"mean={s['mean']:.3f}, median={s['median']:.3f}, "
        f"P95={s['p95']:.3f}, max={s['max']:.3f}"
    )

print("\nLargest displacement locations:")
for r in report["largest_displacements"]:
    print(
        f"Target {r['target_id']:2d} | "
        f"total={r['distance_mm']:7.3f} mm | "
        f"normal={r['absolute_normal_displacement_mm']:7.3f} mm | "
        f"tangent={r['tangential_displacement_mm']:7.3f} mm | "
        f"direction={r['boundary_tangent_angle_deg']:6.2f} deg"
    )

print("\nCSV:", OUT / "boundary_displacement_vectors_v1.csv")
print("\nJSON:", OUT / "boundary_displacement_diagnostic_v1.json")

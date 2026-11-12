from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_RIGID_V10"
OUT.mkdir(parents=True, exist_ok=True)

mica = trimesh.load(
    ROOT / "mica_head_person4_fresh_aligned.obj",
    force="mesh",
    process=False
)

boundary_ids = np.load(
    ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
).astype(int)

v4 = np.load(ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz")

source = np.asarray(mica.vertices, dtype=np.float64)[boundary_ids]
target = v4["anchors"].astype(np.float64)

if source.shape != target.shape or source.shape != (30, 3):
    raise ValueError(
        f"Correspondence shape mismatch: source={source.shape}, target={target.shape}"
    )

# Kabsch rigid alignment: source -> target.
source_center = source.mean(axis=0)
target_center = target.mean(axis=0)

X = source - source_center
Y = target - target_center

U, singular_values, Vt = np.linalg.svd(X.T @ Y)

R = Vt.T @ U.T

if np.linalg.det(R) < 0:
    Vt[-1, :] *= -1
    R = Vt.T @ U.T

t = target_center - R @ source_center

fitted = (R @ source.T).T + t
residual = target - fitted
residual_mm = np.linalg.norm(residual, axis=1) * 1000

def metrics(d):
    return {
        "mean_mm": float(d.mean()),
        "median_mm": float(np.median(d)),
        "p95_mm": float(np.percentile(d, 95)),
        "max_mm": float(d.max()),
        "within_2mm": int(np.sum(d <= 2)),
        "within_5mm": int(np.sum(d <= 5)),
        "within_10mm": int(np.sum(d <= 10))
    }

rotation_angle_deg = float(
    Rotation.from_matrix(R).magnitude() * 180.0 / np.pi
)

# Create a separate diagnostic head. Original MICA stays unchanged.
candidate = mica.copy()
candidate.vertices = (R @ np.asarray(candidate.vertices).T).T + t
candidate.visual.face_colors = [50, 170, 245, 220]

candidate.export(OUT / "mica_correspondence_rigid_candidate_v10.obj")

# Save point correspondence data.
np.savez_compressed(
    OUT / "v10_rigid_correspondence.npz",
    source_boundary=source,
    target_mhr_anchors=target,
    fitted_boundary=fitted,
    residual_vectors=residual,
    residual_distances_mm=residual_mm,
    rotation_matrix=R,
    translation=t
)

point_rows = []
for i in range(30):
    point_rows.append({
        "boundary_order": i,
        "mica_vertex_id": int(boundary_ids[i]),
        "residual_mm": float(residual_mm[i]),
        "dx_mm": float(residual[i, 0] * 1000),
        "dy_mm": float(residual[i, 1] * 1000),
        "dz_mm": float(residual[i, 2] * 1000)
    })

report = {
    "version": "V10_CORRESPONDENCE_CONSTRAINED_RIGID_FIT",
    "correspondences": 30,
    "method": "Kabsch rigid least-squares fit",
    "rotation_matrix": R.tolist(),
    "translation_mm": (t * 1000).tolist(),
    "rotation_angle_degrees": rotation_angle_deg,
    "residual_metrics": metrics(residual_mm),
    "per_point_residuals": point_rows,
    "warnings": [
        "This fit uses boundary points only.",
        "A low boundary residual does not establish facial identity preservation.",
        "The transform is a diagnostic candidate and must not be applied to the production head without facial landmark validation.",
        "No source geometry or skeleton was modified."
    ]
}

(OUT / "v10_rigid_fit_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== V10 CORRESPONDENCE RIGID FIT ==========")
print("Rotation angle:", round(rotation_angle_deg, 4), "degrees")
print("Translation (mm):", np.round(t * 1000, 3))
print("\nResidual metrics:")
for key, value in metrics(residual_mm).items():
    print(f"{key}: {value}")

print("\nReport:", OUT / "v10_rigid_fit_report.json")
print("Candidate OBJ:", OUT / "mica_correspondence_rigid_candidate_v10.obj")
print("\nOriginal MICA, Person 4 body and skeleton unchanged.")

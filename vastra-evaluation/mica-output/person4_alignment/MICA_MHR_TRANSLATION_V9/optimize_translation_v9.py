from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.optimize import minimize

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_TRANSLATION_V9"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load("vastra-evaluation/vastra.npz", allow_pickle=True)
body = trimesh.Trimesh(
    vertices=data["original_vertices"].astype(float),
    faces=data["faces"].astype(int),
    process=False
)

mica = trimesh.load(
    ROOT / "mica_head_person4_fresh_aligned.obj",
    force="mesh",
    process=False
)

boundary_ids = np.load(
    ROOT / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
).astype(int)

boundary = np.asarray(mica.vertices)[boundary_ids].astype(float)

def distances_mm(translation):
    shifted = boundary + translation
    _, distances, _ = trimesh.proximity.closest_point(body, shifted)
    return distances * 1000

def objective(translation):
    d = distances_mm(translation)
    # Mean squared distance; boundary-only objective.
    return float(np.mean(d ** 2))

starts_mm = [
    [0, 0, 0],
    [-0.608, -7.096, 8.876],
    [-0.819, -3.157, 11.354],
    [-0.911, -10.644, 13.313]
]

results = []
bounds = [(-30, 30), (-30, 30), (-30, 30)]

print("Optimizing 3D translation within +/-30 mm per axis...")

for i, start_mm in enumerate(starts_mm):
    result = minimize(
        lambda t: objective(np.asarray(t) / 1000.0),
        np.asarray(start_mm, dtype=float),
        method="Powell",
        bounds=bounds,
        options={
            "maxiter": 120,
            "xtol": 0.02,
            "ftol": 1e-7,
            "disp": False
        }
    )

    shift_mm = result.x
    d = distances_mm(shift_mm / 1000.0)

    item = {
        "start_mm": start_mm,
        "translation_mm": shift_mm.tolist(),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        "objective_mean_squared_mm2": float(np.mean(d**2)),
        "mean_mm": float(d.mean()),
        "median_mm": float(np.median(d)),
        "p95_mm": float(np.percentile(d, 95)),
        "max_mm": float(d.max()),
        "within_5mm": int(np.sum(d <= 5)),
        "within_10mm": int(np.sum(d <= 10))
    }
    results.append(item)

    print(f"\nStart {i+1}: {start_mm}")
    print("  Translation:", np.round(shift_mm, 3))
    print("  Mean:", round(d.mean(), 3), "mm")
    print("  Median:", round(np.median(d), 3), "mm")
    print("  P95:", round(np.percentile(d, 95), 3), "mm")
    print("  Maximum:", round(d.max(), 3), "mm")
    print("  Within 5 mm:", int(np.sum(d <= 5)))
    print("  Optimizer:", result.message)

best = min(results, key=lambda x: x["objective_mean_squared_mm2"])

# Boundary correspondence displacement after the best translation.
best_shift = np.asarray(best["translation_mm"]) / 1000.0
shifted_boundary = boundary + best_shift

closest, distances, face_ids = trimesh.proximity.closest_point(
    body, shifted_boundary
)

np.savez_compressed(
    OUT / "v9_translation_candidate.npz",
    translation_mm=np.asarray(best["translation_mm"]),
    original_mica_boundary=boundary,
    translated_mica_boundary=shifted_boundary,
    closest_mhr_points=closest,
    distances_mm=distances * 1000,
    closest_mhr_face_ids=face_ids
)

report = {
    "version": "V9_FULL_3D_TRANSLATION_DIAGNOSTIC",
    "objective": "Minimize mean squared closest-surface distance of 30 MICA boundary vertices",
    "bounds_per_axis_mm": [-30, 30],
    "results": results,
    "best_candidate": best,
    "warnings": [
        "This is a boundary-only optimization, not facial landmark alignment.",
        "The optimizer may find a geometrically close but anatomically incorrect MHR surface.",
        "A translation would move the entire MICA head and affect facial alignment.",
        "No production mesh or source file was modified."
    ]
}

(OUT / "v9_translation_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n========== V9 BEST CANDIDATE ==========")
print("Translation (mm):", np.round(best["translation_mm"], 3))
print("Mean distance:", round(best["mean_mm"], 3), "mm")
print("P95 distance:", round(best["p95_mm"], 3), "mm")
print("Maximum distance:", round(best["max_mm"], 3), "mm")
print("Within 5 mm:", best["within_5mm"])
print("\nSaved:", OUT / "v9_translation_report.json")
print("No mesh vertices or source files were modified.")

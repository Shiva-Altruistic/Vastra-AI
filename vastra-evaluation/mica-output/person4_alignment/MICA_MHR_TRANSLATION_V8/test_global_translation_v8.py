from pathlib import Path
import json
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_TRANSLATION_V8"
OUT.mkdir(parents=True, exist_ok=True)

body_data = np.load("vastra-evaluation/vastra.npz", allow_pickle=True)
body = trimesh.Trimesh(
    vertices=body_data["original_vertices"].astype(float),
    faces=body_data["faces"].astype(int),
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

vertices = np.asarray(mica.vertices, dtype=float)
boundary = vertices[boundary_ids]

def measure(points):
    _, distances, _ = trimesh.proximity.closest_point(body, points)
    mm = distances * 1000
    return {
        "mean_mm": float(mm.mean()),
        "median_mm": float(np.median(mm)),
        "p95_mm": float(np.percentile(mm, 95)),
        "max_mm": float(mm.max()),
        "within_5mm": int(np.sum(mm <= 5)),
        "within_10mm": int(np.sum(mm <= 10))
    }

# Original displacement vectors from the V7 CSV.
import csv
csv_path = ROOT / "MICA_MHR_BOUNDARY_V7/boundary_displacement_v7.csv"
with open(csv_path, newline="") as f:
    rows = sorted(csv.DictReader(f), key=lambda r: int(r["boundary_order"]))

D = np.array([
    [float(r["dx_mm"]), float(r["dy_mm"]), float(r["dz_mm"])]
    for r in rows
]) / 1000.0

mean_vector = D.mean(axis=0)
median_vector = np.median(D, axis=0)

candidates = {
    "original": np.zeros(3),
    "mean_displacement": mean_vector,
    "median_displacement": median_vector,
    "half_mean_displacement": 0.5 * mean_vector,
    "half_median_displacement": 0.5 * median_vector
}

results = {}
print("\n========== V8 GLOBAL TRANSLATION TEST ==========")

for name, shift in candidates.items():
    result = measure(boundary + shift)
    result["translation_mm"] = (shift * 1000).tolist()
    results[name] = result

    print(f"\n{name}")
    print("  Translation (mm):", np.round(shift*1000, 3))
    print("  Mean distance:", round(result["mean_mm"], 3), "mm")
    print("  Median distance:", round(result["median_mm"], 3), "mm")
    print("  P95 distance:", round(result["p95_mm"], 3), "mm")
    print("  Maximum distance:", round(result["max_mm"], 3), "mm")
    print("  Points within 5 mm:", result["within_5mm"])

# Scan translation along the mean displacement direction.
norm = np.linalg.norm(mean_vector)
if norm > 1e-12:
    direction = mean_vector / norm
    scan = []

    for alpha in np.linspace(-0.5, 1.5, 41):
        shift = alpha * mean_vector
        result = measure(boundary + shift)
        scan.append({
            "alpha": float(alpha),
            "translation_mm": (shift*1000).tolist(),
            **result
        })

    best = min(scan, key=lambda x: x["mean_mm"])
    results["mean_direction_scan"] = scan
    results["best_mean_direction_shift"] = best

    print("\nBEST TRANSLATION ALONG MEAN DISPLACEMENT")
    print("  Alpha:", round(best["alpha"], 3))
    print("  Translation (mm):", np.round(best["translation_mm"], 3))
    print("  Mean distance:", round(best["mean_mm"], 3), "mm")
    print("  P95 distance:", round(best["p95_mm"], 3), "mm")
    print("  Maximum distance:", round(best["max_mm"], 3), "mm")
    print("  Points within 5 mm:", best["within_5mm"])

# Save diagnostic results.
report = {
    "version": "V8_GLOBAL_TRANSLATION_FEASIBILITY",
    "source_geometry_modified": False,
    "facial_landmarks_modified": False,
    "skeleton_modified": False,
    "translation_candidates": {
        k: v for k, v in results.items()
        if k != "mean_direction_scan"
        and k != "best_mean_direction_shift"
    },
    "best_mean_direction_shift": results.get("best_mean_direction_shift")
}

(OUT / "global_translation_v8_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nSaved:", OUT / "global_translation_v8_report.json")
print("No mesh vertices or source files were modified.")

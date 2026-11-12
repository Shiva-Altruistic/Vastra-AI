import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"

MICA_FILE = (
    ROOT / "mica-output/person4_alignment/mica_head_person4_fresh_aligned.obj"
)

# Correct the path if the file is stored in the standard mica-output folder.
if not MICA_FILE.exists():
    MICA_FILE = Path(
        "vastra-evaluation/mica-output/mica-output/"
        "person4_alignment/mica_head_person4_fresh_aligned.obj"
    )

if not MICA_FILE.exists():
    candidates = list(
        Path("vastra-evaluation/mica-output").rglob(
            "mica_head_person4_fresh_aligned.obj"
        )
    )
    if not candidates:
        raise FileNotFoundError("Aligned MICA head OBJ not found.")
    MICA_FILE = candidates[0]

mica = trimesh.load(MICA_FILE, force="mesh", process=False)
mica_vertices = np.asarray(mica.vertices, dtype=np.float64)

report = {
    "stage": "Cut Simulation V1 anatomical region comparison",
    "mica_file": str(MICA_FILE),
    "mica_vertex_count": len(mica_vertices),
    "regions": []
}

mica_tree = cKDTree(mica_vertices)

for region_id in (0, 1):
    path = OUT / f"region_{region_id:02d}.ply"
    mesh = trimesh.load(path, force="mesh", process=False)
    v = np.asarray(mesh.vertices, dtype=np.float64)

    tree = cKDTree(v)
    distances, _ = tree.query(mica_vertices, k=1)

    nearest_mica, _ = mica_tree.query(v, k=1)

    stats = {
        "region": region_id,
        "vertices": len(v),
        "faces": len(mesh.faces),
        "bounds_min": v.min(axis=0).tolist(),
        "bounds_max": v.max(axis=0).tolist(),
        "centroid": v.mean(axis=0).tolist(),
        "mica_to_region_distance_mm": {
            "mean": float(distances.mean() * 1000),
            "median": float(np.median(distances) * 1000),
            "p95": float(np.percentile(distances, 95) * 1000),
            "max": float(distances.max() * 1000),
            "within_5mm_fraction": float(np.mean(distances < 0.005)),
            "within_10mm_fraction": float(np.mean(distances < 0.010)),
        },
        "region_to_mica_distance_mm": {
            "median": float(np.median(nearest_mica) * 1000),
            "p95": float(np.percentile(nearest_mica, 95) * 1000),
        }
    }

    report["regions"].append(stats)

    print(f"\n========== REGION {region_id} ==========")
    print("Vertices:", stats["vertices"])
    print("Faces:", stats["faces"])
    print("Bounds min:", np.round(v.min(axis=0), 4))
    print("Bounds max:", np.round(v.max(axis=0), 4))
    print("Centroid:", np.round(v.mean(axis=0), 4))
    print("MICA -> region median distance (mm):",
          stats["mica_to_region_distance_mm"]["median"])
    print("MICA -> region P95 distance (mm):",
          stats["mica_to_region_distance_mm"]["p95"])
    print("MICA vertices within 5mm:",
          round(stats["mica_to_region_distance_mm"]["within_5mm_fraction"] * 100, 2), "%")
    print("MICA vertices within 10mm:",
          round(stats["mica_to_region_distance_mm"]["within_10mm_fraction"] * 100, 2), "%")

(OUT / "anatomical_region_comparison_v1.json").write_text(
    json.dumps(report, indent=2)
)

print("\nReport:", OUT / "anatomical_region_comparison_v1.json")

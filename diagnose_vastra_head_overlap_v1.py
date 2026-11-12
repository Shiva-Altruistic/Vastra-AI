from pathlib import Path
import json
import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
CUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"

MICA = ROOT / "mica_head_person4_fresh_aligned.obj"
REGION0 = CUT / "region_00.ply"
REGION1 = CUT / "region_01.ply"

OUT = CUT / "HEAD_OVERLAP_DIAGNOSTIC_V1"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = 10000
SCALE = 1000.0  # source coordinates in metres


def load(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def sample_surface(mesh, count):
    points, face_ids = trimesh.sample.sample_surface(mesh, count)
    return points


def distances(source_points, target_mesh):
    tree = cKDTree(target_mesh.vertices)
    d, _ = tree.query(source_points, k=1)
    return d * SCALE


def stats(name, values):
    result = {
        "mean_mm": float(np.mean(values)),
        "median_mm": float(np.median(values)),
        "p05_mm": float(np.percentile(values, 5)),
        "p95_mm": float(np.percentile(values, 95)),
        "max_mm": float(np.max(values)),
        "within_2mm_percent": float(np.mean(values <= 2) * 100),
        "within_5mm_percent": float(np.mean(values <= 5) * 100),
        "within_10mm_percent": float(np.mean(values <= 10) * 100),
    }
    print(f"\n{name}")
    for key, value in result.items():
        print(f"  {key}: {value:.3f}")
    return result


def main():
    for path in [MICA, REGION0, REGION1]:
        if not path.exists():
            raise FileNotFoundError(path)

    mica = load(MICA)
    head = load(REGION0)
    body = load(REGION1)

    print("Sampling mesh surfaces...")
    mica_points = sample_surface(mica, SAMPLES)
    head_points = sample_surface(head, SAMPLES)
    body_points = sample_surface(body, SAMPLES)

    report = {
        "units": "millimetres",
        "method": "surface samples to nearest mesh vertex; approximate proximity, not exact triangle distance",
        "mica_to_mhr_head": stats(
            "MICA surface -> MHR head-side vertices",
            distances(mica_points, head)
        ),
        "mhr_head_to_mica": stats(
            "MHR head-side surface -> MICA vertices",
            distances(head_points, mica)
        ),
        "mica_to_mhr_body": stats(
            "MICA surface -> MHR body-side vertices",
            distances(mica_points, body)
        ),
        "mhr_body_to_mica": stats(
            "MHR body-side surface -> MICA vertices",
            distances(body_points, mica)
        ),
        "bounds_mm": {
            "mica": (mica.bounds * SCALE).tolist(),
            "mhr_head": (head.bounds * SCALE).tolist(),
            "mhr_body": (body.bounds * SCALE).tolist()
        },
        "source_meshes_modified": False,
        "skeleton_modified": False,
        "limitations": [
            "Nearest-vertex distances approximate surface distance.",
            "This does not prove mesh intersection or watertight attachment.",
            "No geometry is modified."
        ]
    }

    path = OUT / "head_overlap_report.json"
    path.write_text(json.dumps(report, indent=2))

    print("\nReport:", path)
    print("\nDIAGNOSTIC COMPLETE — source meshes unchanged.")


if __name__ == "__main__":
    main()

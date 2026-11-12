from pathlib import Path
import json
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
CUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"

MICA_PATH = ROOT / "mica_head_person4_fresh_aligned.obj"
MHR_PATH = CUT / "region_00.ply"

OUT = CUT / "SURFACE_FIT_V2"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = 20000
SCALE = 1000.0


def load(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def sample(mesh):
    points, face_ids = trimesh.sample.sample_surface(mesh, SAMPLES)
    return points, face_ids


def closest(source_points, target_mesh):
    # Exact closest points on target triangles.
    points, distances, triangle_ids = trimesh.proximity.closest_point(
        target_mesh, source_points
    )
    return points, distances * SCALE, triangle_ids


def summarize(name, distances):
    result = {
        "mean_mm": float(np.mean(distances)),
        "median_mm": float(np.median(distances)),
        "p95_mm": float(np.percentile(distances, 95)),
        "maximum_mm": float(np.max(distances)),
        "within_2mm_percent": float(np.mean(distances <= 2) * 100),
        "within_5mm_percent": float(np.mean(distances <= 5) * 100),
        "within_10mm_percent": float(np.mean(distances <= 10) * 100),
    }

    print(f"\n{name}")
    for key, value in result.items():
        print(f"{key}: {value:.3f}")

    return result


def main():
    mica = load(MICA_PATH)
    mhr = load(MHR_PATH)

    print("Sampling MICA surface...")
    mica_points, mica_faces = sample(mica)

    print("Sampling MHR head-side surface...")
    mhr_points, mhr_faces = sample(mhr)

    print("Calculating exact MICA -> MHR distances...")
    mica_closest, mica_dist, mica_target_faces = closest(
        mica_points, mhr
    )

    print("Calculating exact MHR -> MICA distances...")
    mhr_closest, mhr_dist, mhr_target_faces = closest(
        mhr_points, mica
    )

    report = {
        "method": "Exact closest point on target triangles using trimesh proximity",
        "units": "mm",
        "mica_to_mhr": summarize("MICA -> MHR", mica_dist),
        "mhr_to_mica": summarize("MHR -> MICA", mhr_dist),
        "intersection_test": {
            "performed": False,
            "reason": "Surface proximity alone does not prove mesh intersection."
        },
        "source_geometry_modified": False,
        "skeleton_modified": False
    }

    # Colour MICA faces according to their sampled distance to MHR.
    # Assign each sample's distance to its source face, then average.
    face_sum = np.zeros(len(mica.faces))
    face_count = np.zeros(len(mica.faces))

    np.add.at(face_sum, mica_faces, mica_dist)
    np.add.at(face_count, mica_faces, 1)

    face_dist = np.divide(
        face_sum,
        face_count,
        out=np.full_like(face_sum, np.nan),
        where=face_count > 0
    )

    valid = np.isfinite(face_dist)
    fill = np.nanmedian(face_dist)
    face_dist[~valid] = fill

    # Blue = close, red = far.
    normalized = np.clip(face_dist / 40.0, 0, 1)

    colors = np.zeros((len(mica.faces), 4), dtype=np.uint8)
    colors[:, 0] = (255 * normalized).astype(np.uint8)
    colors[:, 1] = (80 * (1 - normalized)).astype(np.uint8)
    colors[:, 2] = (255 * (1 - normalized)).astype(np.uint8)
    colors[:, 3] = 255

    colored = mica.copy()
    colored.visual.face_colors = colors

    colored.export(OUT / "mica_surface_fit_heatmap.ply")

    report_path = OUT / "surface_fit_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\nExact surface-distance audit completed.")
    print("Heatmap:", OUT / "mica_surface_fit_heatmap.ply")
    print("Report:", report_path)
    print("Original meshes unchanged.")


if __name__ == "__main__":
    main()

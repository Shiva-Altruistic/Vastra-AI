from pathlib import Path
import json
import csv
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
CUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"

MICA_PATH = ROOT / "mica_head_person4_fresh_aligned.obj"
MHR_PATH = CUT / "region_00.ply"

OUT = CUT / "SURFACE_RELATIONSHIP_V3"
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = 30000
SCALE = 1000.0


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")
    return mesh


def sample_surface(mesh, count):
    points, face_ids = trimesh.sample.sample_surface(mesh, count)
    return points, face_ids


def summarize(values):
    values = np.asarray(values)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(np.min(values)),
        "max": float(np.max(values))
    }


def analyze_direction(source, target, source_name, target_name):
    points, source_face_ids = sample_surface(source, SAMPLES)

    closest, distances, target_face_ids = trimesh.proximity.closest_point(
        target, points
    )

    source_normals = source.face_normals[source_face_ids]
    target_normals = target.face_normals[target_face_ids]

    delta = points - closest

    # Signed displacement relative to target's local face normal.
    signed_offset = np.einsum(
        "ij,ij->i", delta, target_normals
    ) * SCALE

    # Face-normal agreement. Near +1 means similar orientation;
    # near -1 means opposite orientation.
    normal_dot = np.einsum(
        "ij,ij->i", source_normals, target_normals
    )

    distance_mm = distances * SCALE

    result = {
        "source": source_name,
        "target": target_name,
        "distance_mm": summarize(distance_mm),
        "signed_target_normal_offset_mm": summarize(signed_offset),
        "normal_dot": summarize(normal_dot),
        "positive_signed_count": int(np.sum(signed_offset > 0)),
        "negative_signed_count": int(np.sum(signed_offset < 0)),
        "near_parallel_percent": float(
            np.mean(np.abs(normal_dot) >= 0.9) * 100
        ),
        "similarly_oriented_percent": float(
            np.mean(normal_dot >= 0.9) * 100
        ),
        "oppositely_oriented_percent": float(
            np.mean(normal_dot <= -0.9) * 100
        )
    }

    rows = []
    for i in range(len(points)):
        rows.append([
            i,
            distance_mm[i],
            signed_offset[i],
            normal_dot[i],
            *points[i],
            *closest[i],
            int(source_face_ids[i]),
            int(target_face_ids[i])
        ])

    csv_path = OUT / f"{source_name.lower()}_to_{target_name.lower()}.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sample_id", "distance_mm", "signed_target_normal_offset_mm",
            "normal_dot",
            "source_x", "source_y", "source_z",
            "closest_x", "closest_y", "closest_z",
            "source_face_id", "target_face_id"
        ])
        writer.writerows(rows)

    return result


def mesh_info(mesh):
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "euler_number": int(mesh.euler_number)
    }


def main():
    mica = load_mesh(MICA_PATH)
    mhr = load_mesh(MHR_PATH)

    print("MICA mesh:", mesh_info(mica))
    print("MHR head-side mesh:", mesh_info(mhr))

    print("\nAnalyzing MICA -> MHR...")
    mica_to_mhr = analyze_direction(
        mica, mhr, "MICA", "MHR"
    )

    print("\nAnalyzing MHR -> MICA...")
    mhr_to_mica = analyze_direction(
        mhr, mica, "MHR", "MICA"
    )

    report = {
        "units": "millimetres",
        "sample_count_per_direction": SAMPLES,
        "mica_mesh": mesh_info(mica),
        "mhr_mesh": mesh_info(mhr),
        "mica_to_mhr": mica_to_mhr,
        "mhr_to_mica": mhr_to_mica,
        "intersection_status": (
            "NOT_DETERMINED: signed normal offsets and proximity "
            "do not prove triangle intersection or penetration."
        ),
        "source_geometry_modified": False,
        "skeleton_modified": False
    }

    report_path = OUT / "surface_relationship_v3_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    print("\n========== SURFACE RELATIONSHIP V3 ==========")

    for name, result in [
        ("MICA -> MHR", mica_to_mhr),
        ("MHR -> MICA", mhr_to_mica)
    ]:
        print(f"\n{name}")
        print("Distance mean:", result["distance_mm"]["mean"], "mm")
        print("Signed offset mean:",
              result["signed_target_normal_offset_mm"]["mean"], "mm")
        print("Signed offset range:",
              result["signed_target_normal_offset_mm"]["min"],
              "to",
              result["signed_target_normal_offset_mm"]["max"], "mm")
        print("Normal dot mean:", result["normal_dot"]["mean"])
        print("Similar orientation:",
              result["similarly_oriented_percent"], "%")
        print("Opposite orientation:",
              result["oppositely_oriented_percent"], "%")

    print("\nReport:", report_path)
    print("CSV files:", OUT)
    print("Original meshes unchanged.")


if __name__ == "__main__":
    main()

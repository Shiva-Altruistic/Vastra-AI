from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.cross_section_engine import extract_cross_sections

NPZ_PATH = ROOT / "outputs" / "person_person_0.npz"
OUT_PATH = ROOT / "body-measurement-engine" / "inspection" / "torso_loop_diagnostics.csv"

data = np.load(NPZ_PATH)

vertices = data["vertices"].astype(np.float64)
faces = data["faces"].astype(np.int64)
keypoints = data["pred_keypoints_3d"].astype(np.float64)
translation = data["camera_translation"].reshape(-1, 3)[0].astype(np.float64)

# Match the coordinate transform used when SAM 3D exported the mesh.
keypoints = (keypoints + translation) * np.array([1.0, -1.0, -1.0])

import trimesh
mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (keypoints[9] + keypoints[10]) / 2.0
shoulder = (keypoints[5] + keypoints[6]) / 2.0
span = shoulder[1] - hip[1]

fractions = [0.750, 0.775, 0.780, 0.785, 0.790, 0.795, 0.800]

rows = []

print("\nTORSO LOOP DIAGNOSTICS")
print(f"Mesh: {len(vertices)} vertices, {len(faces)} faces")
print(f"Hip Y: {hip[1]:.6f} | Shoulder Y: {shoulder[1]:.6f}")
print("\nEach loop is ranked by perimeter within its section.")
print("Centre distance is measured in XZ from the interpolated torso centreline.\n")

for fraction in fractions:
    origin = hip + fraction * (shoulder - hip)
    sections = extract_cross_sections(
        mesh,
        plane_origin=origin,
        plane_normal=np.array([0.0, 1.0, 0.0])
    )

    print(f"\nFRACTION {fraction:.3f} | Y={origin[1]:.6f} | loops={len(sections)}")
    print("rank  perimeter_cm  area_cm2  width_cm  depth_cm  center_dist_cm  centroid_x  centroid_z")

    for rank, section in enumerate(
        sorted(sections, key=lambda s: s.perimeter, reverse=True), start=1
    ):
        points = np.asarray(section.points, dtype=np.float64)
        centroid = points.mean(axis=0)

        center_dist = np.linalg.norm(centroid[[0, 2]] - origin[[0, 2]])

        perimeter_cm = section.perimeter * 98.6728
        area_cm2 = section.area * (98.6728 ** 2)
        width_cm = section.width * 98.6728
        depth_cm = section.depth * 98.6728
        center_dist_cm = center_dist * 98.6728

        print(
            f"{rank:>4}  {perimeter_cm:>12.2f}  {area_cm2:>9.2f}"
            f"  {width_cm:>8.2f}  {depth_cm:>8.2f}"
            f"  {center_dist_cm:>14.2f}"
            f"  {centroid[0]:>10.4f}  {centroid[2]:>10.4f}"
        )

        rows.append({
            "fraction": fraction,
            "plane_y": origin[1],
            "rank_by_perimeter": rank,
            "perimeter_cm": perimeter_cm,
            "area_cm2": area_cm2,
            "width_cm": width_cm,
            "depth_cm": depth_cm,
            "center_distance_cm": center_dist_cm,
            "centroid_x": centroid[0],
            "centroid_z": centroid[2],
            "point_count": len(points),
        })

import csv
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved diagnostics: {OUT_PATH}")

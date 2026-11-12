from pathlib import Path
import sys
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "body-measurement-engine" / "src"
sys.path.insert(0, str(SRC))

from measurement_engine.cross_section_engine import scan_parallel_sections


INPUT = ROOT / "body-measurement-engine" / "outputs" / "body_aligned_geometry.npz"
OUTPUT = ROOT / "body-measurement-engine" / "inspection"

KNOWN_HEIGHT_CM = 175.0
START_OFFSET_CM = -10.3
END_OFFSET_CM = -20.0
STEP_CM = 0.1

data = np.load(INPUT)

vertices = np.asarray(data["vertices"], dtype=np.float64)
faces = np.asarray(data["faces"], dtype=np.int64)
keypoints = np.asarray(data["aligned_keypoints"], dtype=np.float64)

mesh_height = float(np.ptp(vertices[:, 1]))
scale = KNOWN_HEIGHT_CM / mesh_height

hip_center = (keypoints[9] + keypoints[10]) / 2.0
hip_y = float(hip_center[1])

offsets_cm = np.round(
    np.arange(START_OFFSET_CM, END_OFFSET_CM - STEP_CM / 2, -STEP_CM),
    4,
)
offsets_mesh = offsets_cm / scale

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

results = scan_parallel_sections(
    mesh=mesh,
    origin=np.array([hip_center[0], hip_y, hip_center[2]]),
    normal=np.array([0.0, 1.0, 0.0]),
    offsets=offsets_mesh,
)

csv_path = OUTPUT / "generic_cross_section_regression.csv"
OUTPUT.mkdir(parents=True, exist_ok=True)

rows = []

for scan in results:
    offset_cm = scan["offset"] * scale
    sections = scan["sections"]

    for rank, section in enumerate(sections, start=1):
        rows.append({
            "offset_cm": offset_cm,
            "contour_rank_by_area": rank,
            "perimeter_cm": section.perimeter * scale,
            "area_cm2": section.area * scale ** 2,
            "width_cm": section.width * scale,
            "depth_cm": section.depth * scale,
            "centroid_x_cm": section.centroid[0] * scale,
            "centroid_y_cm": section.centroid[1] * scale,
            "centroid_z_cm": section.centroid[2] * scale,
        })

with csv_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("=" * 72)
print("GENERIC CROSS-SECTION ENGINE — REGRESSION TEST")
print("=" * 72)
print(f"Mesh vertices:          {len(vertices):,}")
print(f"Mesh faces:             {len(faces):,}")
print(f"Mesh height:            {mesh_height:.6f} units")
print(f"Calibration:            {KNOWN_HEIGHT_CM:.2f} cm")
print(f"Scale:                  {scale:.4f} cm/unit")
print(f"Planes scanned:         {len(results)}")
print(f"Total closed contours:  {len(rows)}")
print()

print("FIRST FIVE PLANES")
for scan in results[:5]:
    sections = scan["sections"]
    perimeters = [
        round(s.perimeter * scale, 2)
        for s in sections[:2]
    ]
    print(
        f"Offset {scan['offset'] * scale:8.3f} cm | "
        f"closed contours {len(sections):2d} | "
        f"largest perimeters {perimeters}"
    )

print()
print("LAST FIVE PLANES")
for scan in results[-5:]:
    sections = scan["sections"]
    perimeters = [
        round(s.perimeter * scale, 2)
        for s in sections[:2]
    ]
    print(
        f"Offset {scan['offset'] * scale:8.3f} cm | "
        f"closed contours {len(sections):2d} | "
        f"largest perimeters {perimeters}"
    )

print()
print(f"Saved: {csv_path}")

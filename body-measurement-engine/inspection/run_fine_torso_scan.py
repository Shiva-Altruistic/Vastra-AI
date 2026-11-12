from pathlib import Path
import sys
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.cross_section_engine import scan_parallel_sections

data = np.load(ROOT / "outputs" / "person_person_0.npz")

HEIGHT_CM = 175.0

vertices = data["vertices"].astype(float)
faces = data["faces"].astype(np.int64)
keypoints = data["pred_keypoints_3d"].astype(float)
translation = data["camera_translation"].astype(float).reshape(1, 3)

# Convert landmarks into the exported mesh coordinate frame.
keypoints = (keypoints + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

scale = HEIGHT_CM / np.ptp(vertices[:, 1])

hip = (keypoints[9] + keypoints[10]) / 2.0
shoulder = (keypoints[5] + keypoints[6]) / 2.0

direction = shoulder - hip
vertical_span = direction[1]

if vertical_span <= 0:
    raise RuntimeError("Invalid transformed shoulder-to-hip direction.")

fractions = np.round(np.arange(0.025, 0.8001, 0.005), 3)
offsets = fractions * vertical_span

scans = scan_parallel_sections(
    mesh=mesh,
    origin=hip,
    normal=np.array([0.0, 1.0, 0.0]),
    offsets=offsets,
)

rows = []

for fraction, offset, plane in zip(fractions, offsets, scans):
    centre = hip + fraction * direction
    candidates = []

    for rank, section in enumerate(plane["sections"], start=1):
        centroid = np.asarray(section.centroid)

        distance = np.linalg.norm(
            centroid[[0, 2]] - centre[[0, 2]]
        ) * scale

        if distance <= 8.0:
            candidates.append((section, rank, distance))

    if not candidates:
        rows.append({
            "fraction": fraction,
            "offset_cm": offset * scale,
            "plane_y": hip[1] + offset,
            "contour_rank": "",
            "perimeter_cm": "",
            "width_cm": "",
            "depth_cm": "",
            "area_cm2": "",
            "centre_distance_cm": "",
            "candidate_count": 0,
            "status": "NO_CENTRAL_CONTOUR",
        })
        continue

    section, rank, distance = min(
        candidates, key=lambda item: item[2]
    )

    rows.append({
        "fraction": fraction,
        "offset_cm": offset * scale,
        "plane_y": hip[1] + offset,
        "contour_rank": rank,
        "perimeter_cm": section.perimeter * scale,
        "width_cm": section.width * scale,
        "depth_cm": section.depth * scale,
        "area_cm2": section.area * scale**2,
        "centre_distance_cm": distance,
        "candidate_count": len(candidates),
        "status": "GEOMETRIC_CANDIDATE",
    })

output = ROOT / "body-measurement-engine" / "inspection" / "fine_torso_profile.csv"

with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

valid = [r for r in rows if r["perimeter_cm"] != ""]

print("=" * 65)
print("FINE-RESOLUTION TORSO PROFILE")
print("=" * 65)
print(f"Mesh height:             {np.ptp(vertices[:, 1]):.6f} units")
print(f"Calibration:             {HEIGHT_CM:.2f} cm")
print(f"Scale:                   {scale:.4f} cm/unit")
print(f"Shoulder-hip span:       {vertical_span * scale:.2f} cm")
print(f"Sampling interval:       {0.005 * vertical_span * scale:.3f} cm")
print(f"Profile levels:          {len(rows)}")
print(f"Central contours found:  {len(valid)}")

if valid:
    minimum = min(valid, key=lambda r: float(r["perimeter_cm"]))
    print("\nMINIMUM PERIMETER CANDIDATE")
    print(f"Fraction:   {float(minimum['fraction']):.3f}")
    print(f"Offset:     {float(minimum['offset_cm']):.2f} cm")
    print(f"Perimeter:  {float(minimum['perimeter_cm']):.2f} cm")

print(f"\nSaved: {output}")
print("Geometric candidates only; anatomical validity is not established.")

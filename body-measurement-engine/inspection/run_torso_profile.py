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
PROFILE_INTERVAL = 0.025  # 2.5% of shoulder-to-hip vertical span

data = np.load(INPUT)
vertices = np.asarray(data["vertices"], dtype=np.float64)
faces = np.asarray(data["faces"], dtype=np.int64)
keypoints = np.asarray(data["aligned_keypoints"], dtype=np.float64)

mesh_height = float(np.ptp(vertices[:, 1]))
scale = KNOWN_HEIGHT_CM / mesh_height

shoulder_center = (keypoints[5] + keypoints[6]) / 2.0
hip_center = (keypoints[9] + keypoints[10]) / 2.0

hip_y = float(hip_center[1])
shoulder_y = float(shoulder_center[1])
torso_span = shoulder_y - hip_y

if torso_span <= 0:
    raise ValueError(
        f"Invalid shoulder/hip vertical ordering: "
        f"shoulder_y={shoulder_y:.6f}, hip_y={hip_y:.6f}"
    )

fractions = np.arange(
    PROFILE_INTERVAL,
    1.0,
    PROFILE_INTERVAL,
)
offsets = fractions * torso_span

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

scans = scan_parallel_sections(
    mesh=mesh,
    origin=np.array([hip_center[0], hip_y, hip_center[2]]),
    normal=np.array([0.0, 1.0, 0.0]),
    offsets=offsets,
)

rows = []

for fraction, scan in zip(fractions, scans):
    sections = scan["sections"]

    for rank, section in enumerate(sections, start=1):
        rows.append({
            "fraction_from_hip_to_shoulder": float(fraction),
            "vertical_offset_from_hip_cm": float(scan["offset"] * scale),
            "contour_rank_by_area": rank,
            "perimeter_cm": float(section.perimeter * scale),
            "area_cm2": float(section.area * scale ** 2),
            "width_cm": float(section.width * scale),
            "depth_cm": float(section.depth * scale),
            "centroid_x": float(section.centroid[0]),
            "centroid_y": float(section.centroid[1]),
            "centroid_z": float(section.centroid[2]),
        })

OUTPUT.mkdir(parents=True, exist_ok=True)
csv_path = OUTPUT / "torso_cross_section_profile.csv"

if not rows:
    raise RuntimeError(
        "No closed torso contours were extracted. "
        "Check mesh alignment and shoulder/hip landmarks."
    )

with csv_path.open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print("=" * 72)
print("LANDMARK-ANCHORED TORSO PROFILE")
print("=" * 72)
print(f"Height calibration:       {KNOWN_HEIGHT_CM:.2f} cm")
print(f"Mesh height:              {mesh_height:.6f} units")
print(f"Scale:                    {scale:.4f} cm/unit")
print(f"Hip landmark Y:           {hip_y:.6f}")
print(f"Shoulder landmark Y:      {shoulder_y:.6f}")
print(f"Shoulder-hip span:        {torso_span * scale:.2f} cm")
print(f"Profile levels:           {len(scans)}")
print(f"Closed contours:          {len(rows)}")
print()

print("TORSO PROFILE — LARGEST CONTOUR AT EACH LEVEL")
print("Fraction | Offset from hip | Perimeter | Width | Depth | Contours")

for fraction, scan in zip(fractions, scans):
    sections = scan["sections"]

    if not sections:
        print(
            f"{fraction:7.3f} | "
            f"{scan['offset'] * scale:15.2f} | "
            "NO CLOSED CONTOUR"
        )
        continue

    largest = sections[0]

    print(
        f"{fraction:7.3f} | "
        f"{scan['offset'] * scale:15.2f} | "
        f"{largest.perimeter * scale:9.2f} | "
        f"{largest.width * scale:5.2f} | "
        f"{largest.depth * scale:5.2f} | "
        f"{len(sections):8d}"
    )

print()
print(f"Saved: {csv_path}")
print("NOTE: These are geometric profile levels, not validated anatomical chest/waist locations.")

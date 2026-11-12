from pathlib import Path
import sys
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "body-measurement-engine" / "src"
sys.path.insert(0, str(SRC))

from measurement_engine.cross_section_engine import scan_parallel_sections
from measurement_engine.anatomical_contour_tracker import track_central_contours

INPUT = ROOT / "body-measurement-engine" / "outputs" / "body_aligned_geometry.npz"
OUTPUT = ROOT / "body-measurement-engine" / "inspection"

HEIGHT_CM = 175.0
INTERVAL = 0.025

data = np.load(INPUT)
vertices = np.asarray(data["vertices"], dtype=np.float64)
faces = np.asarray(data["faces"], dtype=np.int64)
kp = np.asarray(data["aligned_keypoints"], dtype=np.float64)

scale = HEIGHT_CM / np.ptp(vertices[:, 1])

hip = (kp[9] + kp[10]) / 2.0
shoulder = (kp[5] + kp[6]) / 2.0
span = shoulder[1] - hip[1]

fractions = np.arange(INTERVAL, 1.0, INTERVAL)
offsets = fractions * span

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False,
)

scans = scan_parallel_sections(
    mesh=mesh,
    origin=hip,
    normal=np.array([0.0, 1.0, 0.0]),
    offsets=offsets,
)

tracks = track_central_contours(
    scans=scans,
    fractions=fractions,
    hip_center=hip,
    shoulder_center=shoulder,
    scale_cm_per_unit=scale,
)

OUTPUT.mkdir(parents=True, exist_ok=True)
csv_path = OUTPUT / "torso_contour_tracking.csv"

fields = [
    "fraction",
    "offset_cm",
    "selected_rank",
    "perimeter_cm",
    "area_cm2",
    "width_cm",
    "depth_cm",
    "centre_distance_cm",
    "continuity_score",
    "status",
]

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for item in tracks:
        writer.writerow({
            "fraction": item.fraction,
            "offset_cm": item.offset_cm,
            "selected_rank": item.selected_rank,
            "perimeter_cm": item.perimeter_cm,
            "area_cm2": item.area_cm2,
            "width_cm": item.width_cm,
            "depth_cm": item.depth_cm,
            "centre_distance_cm": item.centre_distance_cm,
            "continuity_score": item.continuity_score,
            "status": item.status,
        })

print("=" * 100)
print("TORSO ANATOMICAL CONTOUR TRACKING")
print("=" * 100)
print(
    "Fraction | Offset | Rank | Perimeter | Width | Depth | "
    "Centre distance | Continuity | Status"
)

for item in tracks:
    print(
        f"{item.fraction:8.3f} | "
        f"{item.offset_cm:6.2f} | "
        f"{item.selected_rank:4d} | "
        f"{item.perimeter_cm:9.2f} | "
        f"{item.width_cm:5.2f} | "
        f"{item.depth_cm:5.2f} | "
        f"{item.centre_distance_cm:15.2f} | "
        f"{item.continuity_score:10.3f} | "
        f"{item.status}"
    )

print()
print("STATUS COUNTS")

for status in sorted(set(item.status for item in tracks)):
    count = sum(item.status == status for item in tracks)
    print(f"{status}: {count}")

print()
print(f"Saved: {csv_path}")
print("WARNING: Tracked geometric contours are not validated anatomical measurements.")

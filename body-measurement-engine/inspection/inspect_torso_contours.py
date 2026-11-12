from pathlib import Path
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "body-measurement-engine" / "src"))

from measurement_engine.cross_section_engine import scan_parallel_sections

data = np.load(
    ROOT / "body-measurement-engine" / "outputs" / "body_aligned_geometry.npz"
)

vertices = np.asarray(data["vertices"], dtype=np.float64)
faces = np.asarray(data["faces"], dtype=np.int64)
kp = np.asarray(data["aligned_keypoints"], dtype=np.float64)

scale = 175.0 / np.ptp(vertices[:, 1])

hip = (kp[9] + kp[10]) / 2.0
shoulder = (kp[5] + kp[6]) / 2.0

span = shoulder[1] - hip[1]

fractions = np.array([
    0.750, 0.775, 0.800, 0.825, 0.850,
    0.875, 0.900, 0.925, 0.950, 0.975
])

offsets = fractions * span

mesh = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

scans = scan_parallel_sections(
    mesh=mesh,
    origin=np.array([hip[0], hip[1], hip[2]]),
    normal=np.array([0.0, 1.0, 0.0]),
    offsets=offsets
)

print("=" * 105)
print("TORSO CONTOUR IDENTITY INSPECTION")
print("=" * 105)
print(
    "Fraction | Rank | Perimeter | Area | Width | Depth | "
    "Centroid X | Centroid Z | Centre distance"
)

for fraction, scan in zip(fractions, scans):
    expected_x = hip[0] + fraction * (shoulder[0] - hip[0])
    expected_z = hip[2] + fraction * (shoulder[2] - hip[2])

    print("\n" + "-" * 105)
    print(
        f"LEVEL {fraction:.3f} | "
        f"offset {scan['offset'] * scale:.2f} cm | "
        f"{len(scan['sections'])} contours"
    )

    for rank, section in enumerate(scan["sections"], start=1):
        cx, _, cz = section.centroid
        distance = np.sqrt(
            (cx - expected_x) ** 2 +
            (cz - expected_z) ** 2
        ) * scale

        print(
            f"{fraction:7.3f} | "
            f"{rank:4d} | "
            f"{section.perimeter * scale:9.2f} | "
            f"{section.area * scale**2:8.2f} | "
            f"{section.width * scale:6.2f} | "
            f"{section.depth * scale:6.2f} | "
            f"{cx:10.5f} | "
            f"{cz:10.5f} | "
            f"{distance:14.2f} cm"
        )

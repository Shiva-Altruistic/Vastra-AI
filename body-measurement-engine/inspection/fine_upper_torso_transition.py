from pathlib import Path
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.cross_section_engine import extract_cross_sections

data = np.load(ROOT / "outputs" / "person_person_0.npz")

vertices = data["vertices"].astype(np.float64)
faces = data["faces"].astype(np.int64)
kp = data["pred_keypoints_3d"].astype(np.float64)
translation = data["camera_translation"].reshape(-1, 3)[0]

kp = (kp + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (kp[9] + kp[10]) / 2
shoulder = (kp[5] + kp[6]) / 2

scale = 175.0 / (vertices[:, 1].max() - vertices[:, 1].min())

print("\nFINE UPPER-TORSO TRANSITION SCAN")
print("Fraction | Loops | Central P(cm) | Centre(cm) | Width(cm) | Depth(cm) | Status")

for fraction in np.round(np.arange(0.790, 0.8011, 0.001), 3):
    origin = hip + fraction * (shoulder - hip)

    sections = extract_cross_sections(
        mesh,
        plane_origin=origin,
        plane_normal=np.array([0.0, 1.0, 0.0])
    )

    candidates = []

    for section in sections:
        points = np.asarray(section.points)
        centroid = points.mean(axis=0)
        distance = np.linalg.norm(centroid[[0, 2]] - origin[[0, 2]]) * scale

        candidates.append((distance, section))

    candidates.sort(key=lambda item: item[0])

    if not candidates:
        print(f"{fraction:.3f} | 0 | -- | -- | -- | -- | NO_CONTOUR")
        continue

    distance, section = candidates[0]

    perimeter = section.perimeter * scale
    width = section.width * scale
    depth = section.depth * scale

    status = (
        "ISOLATED_CANDIDATE"
        if len(sections) == 3 and distance <= 4.0
        else "TOPOLOGY_OR_CENTRELINE_WARNING"
    )

    print(
        f"{fraction:.3f} | {len(sections):5d} | "
        f"{perimeter:13.2f} | {distance:10.2f} | "
        f"{width:9.2f} | {depth:9.2f} | {status}"
    )

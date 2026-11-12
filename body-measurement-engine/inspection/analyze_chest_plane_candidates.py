from pathlib import Path
import sys
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.cross_section_engine import extract_cross_sections

data = np.load(ROOT / "outputs" / "person_person_0.npz")

vertices = data["vertices"].astype(float)
faces = data["faces"].astype(np.int64)
kp = data["pred_keypoints_3d"].astype(float)
translation = data["camera_translation"].reshape(-1, 3)[0]

# Convert keypoints to the exported mesh coordinate system.
kp = (kp + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (kp[9] + kp[10]) / 2
shoulder = (kp[5] + kp[6]) / 2

mesh_height = vertices[:, 1].max() - vertices[:, 1].min()
scale = 175.0 / mesh_height

def landmark_fraction(point):
    return (point[1] - hip[1]) / (shoulder[1] - hip[1])

landmarks = {
    "right_shoulder": kp[5],
    "left_shoulder": kp[6],
    "right_acromion": kp[67],
    "left_acromion": kp[68],
    "right_elbow": kp[7],
    "left_elbow": kp[8],
    "right_cubital_fossa": kp[65],
    "left_cubital_fossa": kp[66],
    "neck": kp[69],
}

print("\nCHEST-PLANE LANDMARK REFERENCE")
print("Landmark                 Fraction    Height above hip (cm)")

for name, point in landmarks.items():
    fraction = landmark_fraction(point)
    height_cm = (point[1] - hip[1]) * scale
    print(f"{name:25s} {fraction:8.3f} {height_cm:18.2f}")

rows = []
fractions = np.round(np.arange(0.600, 0.798, 0.002), 3)

for fraction in fractions:
    origin = hip + fraction * (shoulder - hip)

    sections = extract_cross_sections(
        mesh,
        plane_origin=origin,
        plane_normal=np.array([0.0, 1.0, 0.0]),
    )

    candidates = []

    for section in sections:
        points = np.asarray(section.points)
        centroid = points.mean(axis=0)
        distance = np.linalg.norm(
            centroid[[0, 2]] - origin[[0, 2]]
        ) * scale

        candidates.append((distance, section))

    candidates.sort(key=lambda item: item[0])

    if not candidates:
        continue

    distance, section = candidates[0]

    rows.append({
        "fraction": fraction,
        "height_above_hip_cm": (origin[1] - hip[1]) * scale,
        "loop_count": len(sections),
        "perimeter_cm": section.perimeter * scale,
        "width_cm": section.width * scale,
        "depth_cm": section.depth * scale,
        "centre_distance_cm": distance,
    })

# Derivatives are diagnostic only; they do not identify anatomy by themselves.
for i, row in enumerate(rows):
    if 0 < i < len(rows) - 1:
        prev_row, next_row = rows[i - 1], rows[i + 1]
        delta_height = (
            next_row["height_above_hip_cm"]
            - prev_row["height_above_hip_cm"]
        )
        for key in ("perimeter_cm", "width_cm", "depth_cm"):
            row[f"{key}_gradient"] = (
                next_row[key] - prev_row[key]
            ) / delta_height
    else:
        for key in ("perimeter_cm", "width_cm", "depth_cm"):
            row[f"{key}_gradient"] = ""

out = ROOT / "body-measurement-engine" / "inspection" / "chest_plane_candidates.csv"
out.parent.mkdir(parents=True, exist_ok=True)

with out.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nTORSO PROFILE — CANDIDATE CHEST REGION")
print("Fraction | Height(cm) | Loops | Perimeter | Width | Depth | Centre(cm)")

for row in rows:
    if 0.700 <= row["fraction"] <= 0.797:
        print(
            f'{row["fraction"]:8.3f} | '
            f'{row["height_above_hip_cm"]:10.2f} | '
            f'{row["loop_count"]:5d} | '
            f'{row["perimeter_cm"]:9.2f} | '
            f'{row["width_cm"]:5.2f} | '
            f'{row["depth_cm"]:5.2f} | '
            f'{row["centre_distance_cm"]:9.2f}'
        )

print(f"\nSaved: {out}")

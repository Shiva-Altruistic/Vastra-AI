from pathlib import Path
import sys
import csv
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.cross_section_engine import extract_cross_sections

NPZ_PATH = ROOT / "outputs" / "person_person_0.npz"
OUT_PATH = ROOT / "body-measurement-engine" / "inspection" / "validated_upper_torso_profile.csv"

CALIBRATED_HEIGHT_CM = 175.0
EXPECTED_LOOP_COUNT = 3
MAX_CENTER_DISTANCE_CM = 4.0
MAX_PERIMETER_STEP_CM = 2.5

data = np.load(NPZ_PATH)

vertices = data["vertices"].astype(np.float64)
faces = data["faces"].astype(np.int64)
keypoints = data["pred_keypoints_3d"].astype(np.float64)
translation = data["camera_translation"].reshape(-1, 3)[0].astype(np.float64)

keypoints = (keypoints + translation) * np.array([1.0, -1.0, -1.0])

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip = (keypoints[9] + keypoints[10]) / 2.0
shoulder = (keypoints[5] + keypoints[6]) / 2.0

mesh_height = float(vertices[:, 1].max() - vertices[:, 1].min())
scale = CALIBRATED_HEIGHT_CM / mesh_height

fractions = np.round(np.arange(0.680, 0.8201, 0.005), 3)

rows = []
previous_perimeter = None

print("\nUPPER-TORSO CONTOUR VALIDATION")
print(f"Height calibration: {CALIBRATED_HEIGHT_CM:.1f} cm")
print(f"Scale: {scale:.4f} cm/unit")
print(f"Expected loops: {EXPECTED_LOOP_COUNT}")
print(f"Maximum centre distance: {MAX_CENTER_DISTANCE_CM:.1f} cm")
print(f"Maximum perimeter step: {MAX_PERIMETER_STEP_CM:.1f} cm\n")

for fraction in fractions:
    origin = hip + fraction * (shoulder - hip)

    sections = extract_cross_sections(
        mesh,
        plane_origin=origin,
        plane_normal=np.array([0.0, 1.0, 0.0])
    )

    # The torso contour should be closest to the interpolated torso centreline.
    candidates = []

    for section in sections:
        points = np.asarray(section.points, dtype=np.float64)
        centroid = points.mean(axis=0)

        center_distance_cm = (
            np.linalg.norm(centroid[[0, 2]] - origin[[0, 2]]) * scale
        )

        candidates.append({
            "section": section,
            "centroid": centroid,
            "center_distance_cm": center_distance_cm,
            "perimeter_cm": section.perimeter * scale,
            "area_cm2": section.area * scale ** 2,
            "width_cm": section.width * scale,
            "depth_cm": section.depth * scale,
        })

    candidates.sort(key=lambda item: item["center_distance_cm"])

    if not candidates:
        print(f"{fraction:.3f} | NO CLOSED CONTOURS")
        rows.append({
            "fraction": fraction,
            "loop_count": 0,
            "perimeter_cm": "",
            "area_cm2": "",
            "width_cm": "",
            "depth_cm": "",
            "center_distance_cm": "",
            "perimeter_step_cm": "",
            "status": "NO_CLOSED_CONTOUR",
        })
        previous_perimeter = None
        continue

    selected = candidates[0]

    perimeter = selected["perimeter_cm"]
    center_distance = selected["center_distance_cm"]

    perimeter_step = (
        abs(perimeter - previous_perimeter)
        if previous_perimeter is not None else 0.0
    )

    reasons = []

    if len(sections) != EXPECTED_LOOP_COUNT:
        reasons.append("TOPOLOGY_CHANGE")

    if center_distance > MAX_CENTER_DISTANCE_CM:
        reasons.append("CENTRELINE_DEVIATION")

    if previous_perimeter is not None and perimeter_step > MAX_PERIMETER_STEP_CM:
        reasons.append("PERIMETER_DISCONTINUITY")

    status = "ACCEPTED_GEOMETRIC_PROFILE" if not reasons else "+".join(reasons)

    print(
        f"{fraction:.3f} | loops={len(sections)}"
        f" | P={perimeter:7.2f} cm"
        f" | W={selected['width_cm']:6.2f} cm"
        f" | D={selected['depth_cm']:6.2f} cm"
        f" | centre={center_distance:5.2f} cm"
        f" | step={perimeter_step:5.2f} cm"
        f" | {status}"
    )

    rows.append({
        "fraction": fraction,
        "loop_count": len(sections),
        "perimeter_cm": perimeter,
        "area_cm2": selected["area_cm2"],
        "width_cm": selected["width_cm"],
        "depth_cm": selected["depth_cm"],
        "center_distance_cm": center_distance,
        "perimeter_step_cm": perimeter_step,
        "status": status,
    })

    previous_perimeter = perimeter

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUT_PATH.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

accepted = [r for r in rows if r["status"] == "ACCEPTED_GEOMETRIC_PROFILE"]

print("\nSUMMARY")
print(f"Accepted levels: {len(accepted)} / {len(rows)}")

if accepted:
    print(
        f"Accepted fraction range: "
        f"{accepted[0]['fraction']:.3f}–{accepted[-1]['fraction']:.3f}"
    )

print(f"Saved: {OUT_PATH}")

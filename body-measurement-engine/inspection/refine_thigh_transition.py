from pathlib import Path
from itertools import combinations
import csv

import numpy as np
import trimesh
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "body_aligned_geometry.npz"
OUT_ALL = ROOT / "inspection" / "dense_transition_all_loops.csv"
OUT_PROFILE = ROOT / "inspection" / "dense_transition_profile.csv"
OUT_PNG = ROOT / "inspection" / "dense_transition_analysis.png"

HEIGHT_CM = 175.0
MESH_HEIGHT = 1.77353847
SCALE = HEIGHT_CM / MESH_HEIGHT

data = np.load(INPUT)
mesh = trimesh.Trimesh(
    vertices=data["vertices"],
    faces=data["faces"],
    process=False
)
keypoints = data["aligned_keypoints"]

hip_y = float(np.mean(keypoints[[9, 10], 1]))
hip_center = keypoints[[9, 10], :][:, [0, 2]].mean(axis=0)

# Offset is measured relative to the hip landmark plane.
# 0.0005 model units = approximately 0.049 cm at 175 cm calibration.
offsets = np.arange(-0.095, -0.1151, -0.0005)
levels = hip_y + offsets

def measure_loop(loop):
    points = np.asarray(loop)[:, [0, 2]]
    if len(points) < 3:
        return None

    x = points[:, 0]
    z = points[:, 1]
    closed = np.vstack([points, points[0]])

    perimeter = np.linalg.norm(
        np.diff(closed, axis=0), axis=1
    ).sum()

    area = 0.5 * abs(
        np.dot(x, np.roll(z, -1)) -
        np.dot(z, np.roll(x, -1))
    )

    return {
        "points": points,
        "area": float(area),
        "perimeter": float(perimeter),
        "width": float(np.ptp(x)),
        "depth": float(np.ptp(z)),
        "cx": float(np.mean(x)),
        "cz": float(np.mean(z)),
    }

def find_pair(candidates):
    valid = []

    for a, b in combinations(candidates, 2):
        if (a["cx"] - hip_center[0]) * (
            b["cx"] - hip_center[0]
        ) >= 0:
            continue

        separation = abs(a["cx"] - b["cx"])
        area_ratio = min(a["area"], b["area"]) / max(
            a["area"], b["area"]
        )
        z_difference = abs(a["cz"] - b["cz"])

        if not 0.12 <= separation <= 0.30:
            continue
        if area_ratio < 0.60:
            continue
        if z_difference > 0.10:
            continue

        positive = a if a["cx"] > hip_center[0] else b
        negative = b if positive is a else a

        # Rank balanced pairs with similar front/back positions.
        score = (
            0.55 * area_ratio
            + 0.30 * max(0, 1 - z_difference / 0.10)
            + 0.15 * max(0, 1 - abs(separation - 0.20) / 0.10)
        )

        valid.append({
            "positive": positive,
            "negative": negative,
            "separation": float(separation),
            "area_ratio": float(area_ratio),
            "z_difference": float(z_difference),
            "score": float(score),
        })

    return max(valid, key=lambda p: p["score"]) if valid else None

all_rows = []
profile = []

for index, (offset, y) in enumerate(zip(offsets, levels)):
    section = mesh.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0]
    )

    loops = []
    if section is not None:
        for loop_index, loop in enumerate(section.discrete):
            m = measure_loop(loop)
            if m is None:
                continue

            loops.append(m)
            all_rows.append({
                "index": index,
                "offset_model_units": offset,
                "offset_cm": offset * SCALE,
                "y_model_units": y,
                "loop_index": loop_index,
                "area": m["area"],
                "perimeter": m["perimeter"],
                "width": m["width"],
                "depth": m["depth"],
                "center_x": m["cx"],
                "center_z": m["cz"],
                "center_distance_from_hip": float(np.hypot(
                    m["cx"] - hip_center[0],
                    m["cz"] - hip_center[1]
                )),
            })

    # Keep sufficiently large loops for thigh-pair detection.
    candidates = [
        m for m in loops
        if m["area"] >= 0.010
        and abs(m["cz"] - hip_center[1]) <= 0.12
    ]

    pair = find_pair(candidates)

    row = {
        "index": index,
        "offset_model_units": offset,
        "offset_cm": offset * SCALE,
        "y_model_units": y,
        "loop_count": len(loops),
        "candidate_count": len(candidates),
        "pair_detected": pair is not None,
    }

    if pair:
        p = pair["positive"]
        n = pair["negative"]

        row.update({
            "pair_score": pair["score"],
            "area_ratio": pair["area_ratio"],
            "separation_model": pair["separation"],
            "separation_cm": pair["separation"] * SCALE,
            "positive_area": p["area"],
            "negative_area": n["area"],
            "positive_perimeter": p["perimeter"],
            "negative_perimeter": n["perimeter"],
            "positive_perimeter_cm": p["perimeter"] * SCALE,
            "negative_perimeter_cm": n["perimeter"] * SCALE,
            "positive_width_cm": p["width"] * SCALE,
            "negative_width_cm": n["width"] * SCALE,
            "positive_depth_cm": p["depth"] * SCALE,
            "negative_depth_cm": n["depth"] * SCALE,
            "positive_cx": p["cx"],
            "negative_cx": n["cx"],
            "positive_cz": p["cz"],
            "negative_cz": n["cz"],
        })

    profile.append(row)

# Identify the first run of at least three consecutive detected pairs.
persistent_start = None

for i in range(len(profile) - 2):
    if all(profile[j]["pair_detected"] for j in range(i, i + 3)):
        persistent_start = i
        break

# Save all contour records.
with OUT_ALL.open("w", newline="") as f:
    fields = sorted({k for r in all_rows for k in r})
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(all_rows)

with OUT_PROFILE.open("w", newline="") as f:
    fields = sorted({k for r in profile for k in r})
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(profile)

print("=" * 72)
print("DENSE PELVIS-TO-THIGH TRANSITION ANALYSIS")
print("=" * 72)
print(f"Height calibration:       {HEIGHT_CM:.1f} cm")
print(f"Scale:                    {SCALE:.4f} cm/model unit")
print(f"Vertical sample spacing:  {0.0005 * SCALE:.4f} cm")
print(f"Scanned sections:         {len(profile)}")
print(f"Scan offset range:        {offsets[0]*SCALE:.3f} to {offsets[-1]*SCALE:.3f} cm")
print(f"Hip landmark Y:           {hip_y:.6f}")

if persistent_start is not None:
    first = profile[persistent_start]
    print("\nPERSISTENT PAIR ONSET")
    print(f"Offset from hip:          {first['offset_cm']:.3f} cm")
    print(f"Y:                        {first['y_model_units']:.6f}")
    print(f"Pair score:               {first['pair_score']:.4f}")
    print(f"Area ratio:               {first['area_ratio']:.4f}")
    print(f"Separation:               {first['separation_cm']:.2f} cm")
else:
    print("\nNo three-section persistent pair detected.")

print("\nDETAILED PROFILE")
for r in profile:
    if r["pair_detected"]:
        print(
            f"offset={r['offset_cm']:7.3f} cm | "
            f"loops={r['loop_count']:2d} | "
            f"+X P={r['positive_perimeter_cm']:6.2f} cm | "
            f"-X P={r['negative_perimeter_cm']:6.2f} cm | "
            f"ratio={r['area_ratio']:.3f}"
        )
    else:
        print(
            f"offset={r['offset_cm']:7.3f} cm | "
            f"loops={r['loop_count']:2d} | no valid thigh pair"
        )

# Plot detection, pair perimeter and area balance.
fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True)

x = np.array([r["offset_cm"] for r in profile])
detected = np.array([r["pair_detected"] for r in profile])

axes[0].plot(
    x,
    [r["loop_count"] for r in profile],
    marker=".",
    label="Intersection loops"
)
axes[0].scatter(
    x[detected],
    [r["loop_count"] for r in profile if r["pair_detected"]],
    label="Valid pair detected",
    s=22
)
axes[0].set_ylabel("Loop count")
axes[0].legend()
axes[0].grid(alpha=0.3)

valid = [r for r in profile if r["pair_detected"]]
if valid:
    vx = [r["offset_cm"] for r in valid]
    axes[1].plot(
        vx, [r["positive_perimeter_cm"] for r in valid],
        label="+X thigh"
    )
    axes[1].plot(
        vx, [r["negative_perimeter_cm"] for r in valid],
        label="-X thigh"
    )
    axes[1].set_ylabel("Perimeter (cm)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        vx, [r["area_ratio"] for r in valid],
        label="Smaller/larger area ratio"
    )
    axes[2].set_ylabel("Area ratio")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

if persistent_start is not None:
    onset_x = profile[persistent_start]["offset_cm"]
    for ax in axes:
        ax.axvline(onset_x, linestyle="--", linewidth=1.2)

axes[2].set_xlabel("Vertical offset from hip landmark (cm)")
axes[2].invert_xaxis()
fig.suptitle("Dense upper-thigh transition scan", fontsize=14)
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")

print("\nSAVED FILES")
print(OUT_ALL)
print(OUT_PROFILE)
print(OUT_PNG)
print("=" * 72)

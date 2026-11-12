from pathlib import Path
from itertools import combinations
import csv

import numpy as np
import trimesh
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "outputs" / "body_aligned_geometry.npz"
OUT_CSV = ROOT / "inspection" / "upper_thigh_tracking.csv"
OUT_PNG = ROOT / "inspection" / "upper_thigh_tracking.png"

data = np.load(INPUT)
vertices = data["vertices"]
faces = data["faces"]
keypoints = data["aligned_keypoints"]

mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

hip_y = float(np.mean(keypoints[[9, 10], 1]))
hip_center = keypoints[[9, 10], :][:, [0, 2]].mean(axis=0)

# Descend from the transition region into the upper thighs.
offsets = np.linspace(-0.090, -0.200, 45)
levels = hip_y + offsets

def metrics(loop):
    points = np.asarray(loop)[:, [0, 2]]
    if len(points) < 3:
        return None

    x, z = points[:, 0], points[:, 1]
    closed = np.vstack([points, points[0]])

    perimeter = np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()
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

def get_candidates(y):
    section = mesh.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0]
    )
    if section is None:
        return []

    result = []
    for loop in section.discrete:
        item = metrics(loop)
        if item is None:
            continue

        # Exclude small arm/fragment loops and loops far from the
        # hip-centre front/back region.
        if item["area"] < 0.010:
            continue
        if abs(item["cz"] - hip_center[1]) > 0.12:
            continue

        result.append(item)

    return result

def pair_score(a, b, previous):
    # Pair must straddle the body's centre in X.
    if (a["cx"] - hip_center[0]) * (b["cx"] - hip_center[0]) >= 0:
        return None

    positive = a if a["cx"] > hip_center[0] else b
    negative = b if positive is a else a

    separation = positive["cx"] - negative["cx"]
    if not 0.12 <= separation <= 0.30:
        return None

    area_ratio = min(a["area"], b["area"]) / max(a["area"], b["area"])
    if area_ratio < 0.60:
        return None

    z_difference = abs(a["cz"] - b["cz"])
    if z_difference > 0.10:
        return None

    # Prefer balanced, substantial, similarly positioned thigh loops.
    balance_score = area_ratio
    z_score = max(0.0, 1.0 - z_difference / 0.10)
    separation_score = max(0.0, 1.0 - abs(separation - 0.20) / 0.10)

    continuity_score = 0.5
    if previous is not None:
        dp = np.hypot(
            positive["cx"] - previous["positive"]["cx"],
            positive["cz"] - previous["positive"]["cz"]
        )
        dn = np.hypot(
            negative["cx"] - previous["negative"]["cx"],
            negative["cz"] - previous["negative"]["cz"]
        )
        continuity_score = np.exp(-(dp + dn) / 0.10)

    score = (
        0.35 * balance_score +
        0.20 * z_score +
        0.15 * separation_score +
        0.30 * continuity_score
    )

    return {
        "positive": positive,
        "negative": negative,
        "separation": float(separation),
        "area_ratio": float(area_ratio),
        "score": float(score),
    }

rows = []
previous = None
started = False
missing_after_start = 0

for y, offset in zip(levels, offsets):
    candidates = get_candidates(y)
    valid_pairs = []

    for a, b in combinations(candidates, 2):
        pair = pair_score(a, b, previous)
        if pair is not None:
            valid_pairs.append(pair)

    if not valid_pairs:
        if started:
            missing_after_start += 1
        rows.append({
            "y": y,
            "offset": offset,
            "status": "NO_VALID_PAIR",
        })
        continue

    best = max(valid_pairs, key=lambda p: p["score"])
    started = True
    missing_after_start = 0
    previous = best

    p = best["positive"]
    n = best["negative"]

    rows.append({
        "y": y,
        "offset": offset,
        "status": "TRACKED",
        "pair_score": best["score"],
        "area_ratio": best["area_ratio"],
        "separation": best["separation"],

        "positive_area": p["area"],
        "positive_perimeter": p["perimeter"],
        "positive_width": p["width"],
        "positive_depth": p["depth"],
        "positive_cx": p["cx"],
        "positive_cz": p["cz"],

        "negative_area": n["area"],
        "negative_perimeter": n["perimeter"],
        "negative_width": n["width"],
        "negative_depth": n["depth"],
        "negative_cx": n["cx"],
        "negative_cz": n["cz"],
    })

# Save all levels, including levels where the pair was not yet valid.
fieldnames = sorted({key for row in rows for key in row})
with OUT_CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

tracked = [r for r in rows if r["status"] == "TRACKED"]

print("=" * 72)
print("INDEPENDENT UPPER-THIGH CONTOUR TRACKING")
print("=" * 72)
print(f"Hip landmark Y:       {hip_y:.6f}")
print(f"Hip centre XZ:        {hip_center}")
print(f"Scanned levels:       {len(levels)}")
print(f"Tracked pair levels:  {len(tracked)}")

if tracked:
    first = tracked[0]
    last = tracked[-1]

    print("\nTRACK RANGE")
    print(f"First tracked Y:      {first['y']:.6f}")
    print(f"Last tracked Y:       {last['y']:.6f}")
    print(f"Vertical span:        {abs(last['y'] - first['y']):.6f} model units")

    print("\nFIRST VALID PAIR")
    print(f"+X area:              {first['positive_area']:.5f}")
    print(f"-X area:              {first['negative_area']:.5f}")
    print(f"+X perimeter:         {first['positive_perimeter']:.5f}")
    print(f"-X perimeter:         {first['negative_perimeter']:.5f}")
    print(f"Area ratio:           {first['area_ratio']:.4f}")
    print(f"Separation:           {first['separation']:.5f}")

    print("\nPROFILE SAMPLES")
    for r in tracked[::max(1, len(tracked) // 8)]:
        print(
            f"Y={r['y']:.5f} | "
            f"+X P={r['positive_perimeter']:.5f} "
            f"W={r['positive_width']:.5f} "
            f"D={r['positive_depth']:.5f} | "
            f"-X P={r['negative_perimeter']:.5f} "
            f"W={r['negative_width']:.5f} "
            f"D={r['negative_depth']:.5f} | "
            f"score={r['pair_score']:.3f}"
        )
else:
    print("\nNo valid thigh pair was tracked.")

# Plot tracked perimeter and cross-sectional dimensions.
if tracked:
    y_values = np.array([r["y"] for r in tracked])

    fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)

    axes[0].plot(
        y_values,
        [r["positive_perimeter"] for r in tracked],
        label="+X thigh perimeter"
    )
    axes[0].plot(
        y_values,
        [r["negative_perimeter"] for r in tracked],
        label="-X thigh perimeter"
    )
    axes[0].set_ylabel("Perimeter (model units)")
    axes[0].set_title("Independent upper-thigh perimeters")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        y_values,
        [r["positive_width"] for r in tracked],
        label="+X width"
    )
    axes[1].plot(
        y_values,
        [r["negative_width"] for r in tracked],
        label="-X width"
    )
    axes[1].set_ylabel("Width (model units)")
    axes[1].set_title("Thigh cross-sectional widths")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(
        y_values,
        [r["positive_depth"] for r in tracked],
        label="+X depth"
    )
    axes[2].plot(
        y_values,
        [r["negative_depth"] for r in tracked],
        label="-X depth"
    )
    axes[2].set_ylabel("Depth (model units)")
    axes[2].set_xlabel("Vertical position Y (model units)")
    axes[2].set_title("Thigh cross-sectional depths")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    # Y decreases downward; show the anatomical progression in that direction.
    axes[2].invert_xaxis()
    fig.suptitle("Upper-thigh contour tracking", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")

print("\nSAVED FILES")
print(OUT_CSV)
if tracked:
    print(OUT_PNG)
print("=" * 72)

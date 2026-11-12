from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "body-measurement-engine/inspection/fine_torso_profile.csv"
OUT = ROOT / "body-measurement-engine/inspection"

with INPUT.open(newline="") as f:
    source = list(csv.DictReader(f))

def number(row, key):
    value = row.get(key, "")
    return float(value) if value not in ("", None) else np.nan

fraction = np.array([number(r, "fraction") for r in source])
offset = np.array([number(r, "offset_cm") for r in source])
perimeter = np.array([number(r, "perimeter_cm") for r in source])
width = np.array([number(r, "width_cm") for r in source])
depth = np.array([number(r, "depth_cm") for r in source])
distance = np.array([number(r, "centre_distance_cm") for r in source])
count = np.array([int(r["candidate_count"]) for r in source])

valid = (
    np.isfinite(fraction)
    & np.isfinite(perimeter)
    & np.isfinite(width)
    & np.isfinite(depth)
)

fraction = fraction[valid]
offset = offset[valid]
perimeter = perimeter[valid]
width = width[valid]
depth = depth[valid]
distance = distance[valid]
count = count[valid]

if len(fraction) < 10:
    raise RuntimeError("Insufficient valid profile sections.")

def smooth(values, window=7):
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")

p_s = smooth(perimeter)
w_s = smooth(width)
d_s = smooth(depth)

# Gradients are expressed per centimetre above the hip.
dp = np.gradient(p_s, offset)
dw = np.gradient(w_s, offset)
dd = np.gradient(d_s, offset)

def extrema(values):
    minima, maxima = [], []
    for i in range(1, len(values) - 1):
        if values[i] <= values[i - 1] and values[i] < values[i + 1]:
            minima.append(i)
        if values[i] >= values[i - 1] and values[i] > values[i + 1]:
            maxima.append(i)
    return minima, maxima

p_min, p_max = extrema(p_s)
w_min, w_max = extrema(w_s)
d_min, d_max = extrema(d_s)

# These are search zones along the hip-to-shoulder span,
# not definitive anatomical labels.
zones = [
    ("LOWER_ABDOMEN_SEARCH", 0.10, 0.40),
    ("WAIST_SEARCH",         0.40, 0.60),
    ("UPPER_ABDOMEN_SEARCH", 0.60, 0.72),
    ("LOWER_CHEST_SEARCH",   0.72, 0.80),
]

def nearest_extrema(indices, lo, hi):
    return [
        i for i in indices
        if lo <= fraction[i] <= hi
    ]

zone_rows = []

for name, lo, hi in zones:
    ids = np.where((fraction >= lo) & (fraction <= hi))[0]
    if len(ids) == 0:
        continue

    i_min = ids[np.argmin(p_s[ids])]
    i_max = ids[np.argmax(p_s[ids])]

    local_p_min = nearest_extrema(p_min, lo, hi)
    local_p_max = nearest_extrema(p_max, lo, hi)

    zone_rows.append({
        "zone": name,
        "fraction_start": lo,
        "fraction_end": hi,
        "minimum_perimeter_fraction": fraction[i_min],
        "minimum_perimeter_offset_cm": offset[i_min],
        "minimum_perimeter_cm": p_s[i_min],
        "maximum_perimeter_fraction": fraction[i_max],
        "maximum_perimeter_offset_cm": offset[i_max],
        "maximum_perimeter_cm": p_s[i_max],
        "local_perimeter_minima": len(local_p_min),
        "local_perimeter_maxima": len(local_p_max),
        "width_at_minimum_cm": w_s[i_min],
        "depth_at_minimum_cm": d_s[i_min],
    })

# Flag abrupt geometric changes using robust gradient thresholds.
def robust_limit(values):
    med = np.median(values)
    mad = np.median(np.abs(values - med))
    return med + 4.0 * max(1.4826 * mad, 1e-8)

gradient_score = (
    np.abs(dp) / max(np.median(np.abs(dp)), 1e-8)
    + np.abs(dw) / max(np.median(np.abs(dw)), 1e-8)
    + np.abs(dd) / max(np.median(np.abs(dd)), 1e-8)
)

limit = robust_limit(gradient_score)
abrupt = gradient_score > limit

profile_path = OUT / "anatomical_region_profile.csv"
with profile_path.open("w", newline="") as f:
    fields = [
        "fraction", "offset_cm",
        "perimeter_raw_cm", "perimeter_smoothed_cm",
        "width_raw_cm", "width_smoothed_cm",
        "depth_raw_cm", "depth_smoothed_cm",
        "perimeter_gradient_cm_per_cm",
        "width_gradient_cm_per_cm",
        "depth_gradient_cm_per_cm",
        "centre_distance_cm", "candidate_count",
        "abrupt_change",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for i in range(len(fraction)):
        writer.writerow({
            "fraction": fraction[i],
            "offset_cm": offset[i],
            "perimeter_raw_cm": perimeter[i],
            "perimeter_smoothed_cm": p_s[i],
            "width_raw_cm": width[i],
            "width_smoothed_cm": w_s[i],
            "depth_raw_cm": depth[i],
            "depth_smoothed_cm": d_s[i],
            "perimeter_gradient_cm_per_cm": dp[i],
            "width_gradient_cm_per_cm": dw[i],
            "depth_gradient_cm_per_cm": dd[i],
            "centre_distance_cm": distance[i],
            "candidate_count": count[i],
            "abrupt_change": bool(abrupt[i]),
        })

zone_path = OUT / "anatomical_region_candidates.csv"
with zone_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=zone_rows[0].keys())
    writer.writeheader()
    writer.writerows(zone_rows)

# Plot the geometric signals and detected transitions.
fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)

signals = [
    (p_s, perimeter, "Perimeter (cm)", p_min, p_max),
    (w_s, width, "Width (cm)", w_min, w_max),
    (d_s, depth, "Depth (cm)", d_min, d_max),
]

for ax, (smoothed, raw, label, minima, maxima) in zip(axes, signals):
    ax.plot(fraction, raw, alpha=0.25, label="Raw")
    ax.plot(fraction, smoothed, label="Smoothed")
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
    ax.legend()

    for i in minima:
        ax.scatter(fraction[i], smoothed[i], marker="v")
    for i in maxima:
        ax.scatter(fraction[i], smoothed[i], marker="^")

for name, lo, hi in zones:
    axes[0].axvspan(lo, hi, alpha=0.07)
    axes[0].text((lo + hi) / 2, 0.97, name.replace("_SEARCH", ""),
                 transform=axes[0].get_xaxis_transform(),
                 ha="center", va="top", fontsize=8)

for i in np.where(abrupt)[0]:
    for ax in axes:
        ax.axvline(fraction[i], alpha=0.12, linestyle="--")

axes[-1].set_xlabel("Fraction of hip-to-shoulder span")
fig.suptitle("Torso Geometric Profile and Anatomical Search Zones")
fig.tight_layout()

plot_path = OUT / "anatomical_region_profile.png"
fig.savefig(plot_path, dpi=160)
plt.close(fig)

print("=" * 72)
print("ANATOMICAL REGION ANALYSIS")
print("=" * 72)
print(f"Valid sections: {len(fraction)}")
print(f"Perimeter local minima: {len(p_min)}")
print(f"Perimeter local maxima: {len(p_max)}")
print(f"Width local minima/maxima: {len(w_min)}/{len(w_max)}")
print(f"Depth local minima/maxima: {len(d_min)}/{len(d_max)}")
print(f"Abrupt-change sections: {int(abrupt.sum())}")

print("\nSEARCH ZONE SUMMARY")
for row in zone_rows:
    print(
        f"{row['zone']:24s} "
        f"min={row['minimum_perimeter_cm']:.2f} cm "
        f"at {row['minimum_perimeter_offset_cm']:.2f} cm | "
        f"max={row['maximum_perimeter_cm']:.2f} cm "
        f"at {row['maximum_perimeter_offset_cm']:.2f} cm"
    )

print("\nSaved:")
print(profile_path)
print(zone_path)
print(plot_path)
print("\nThese zones are geometric search regions, not validated anatomical labels.")

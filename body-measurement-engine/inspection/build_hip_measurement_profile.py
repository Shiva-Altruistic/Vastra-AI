from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]

CANDIDATES = ROOT / "hip_plane_candidates.csv"
CONSENSUS = ROOT / "hip_consensus_result.json"
GEOMETRY = PROJECT / "body-measurement-engine" / "outputs" / "body_aligned_geometry.npz"

KNOWN_HEIGHT_CM = 170.0
SCORE_TOLERANCE = 0.01

df = pd.read_csv(CANDIDATES)
consensus_data = json.loads(CONSENSUS.read_text())
geometry = np.load(GEOMETRY)

vertices = geometry["vertices"]
keypoints = geometry["aligned_keypoints"]

mesh_height = float(np.ptp(vertices[:, 1]))
scale = KNOWN_HEIGHT_CM / mesh_height
hip_y = float(keypoints[[9, 10], 1].mean())

required = [
    "y", "perimeter", "width", "depth", "area",
    "compactness", "center_distance", "total_score"
]

missing = set(required).difference(df.columns)
if missing:
    raise ValueError(f"Missing candidate columns: {sorted(missing)}")

df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
df = df.sort_values("y").reset_index(drop=True)

for column in ["perimeter", "width", "depth"]:
    df[f"{column}_cm"] = df[column] * scale

# Preserve the selector's near-best candidate band.
best_score = float(df["total_score"].max())
accepted = df[
    df["total_score"] >= best_score - SCORE_TOLERANCE
].copy()

if accepted.empty:
    raise RuntimeError("No accepted candidates in score band.")

def nearest_to_y(frame, target_y):
    index = (frame["y"] - target_y).abs().idxmin()
    return frame.loc[index]

# These are separate geometric references, not interchangeable definitions.
landmark_plane = nearest_to_y(df, hip_y)
maximum_width_plane = df.loc[df["width"].idxmax()]
maximum_perimeter_plane = df.loc[df["perimeter"].idxmax()]
maximum_depth_plane = df.loc[df["depth"].idxmax()]

def describe(row):
    return {
        "y_model_units": float(row["y"]),
        "height_relative_to_hip_landmark_cm": float(
            (row["y"] - hip_y) * scale
        ),
        "perimeter_cm": float(row["perimeter_cm"]),
        "width_cm": float(row["width_cm"]),
        "depth_cm": float(row["depth_cm"]),
        "area_model_units_squared": float(row["area"]),
        "center_distance_model_units": float(row["center_distance"]),
        "selection_score": float(row["total_score"]),
    }

accepted_span_cm = float(
    (accepted["y"].max() - accepted["y"].min()) * scale
)

variation = {}
for metric in ["perimeter_cm", "width_cm", "depth_cm"]:
    values = accepted[metric]
    variation[metric] = {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "range": float(values.max() - values.min()),
    }

report = {
    "status": "PROVISIONAL_GEOMETRIC_PROFILE",
    "known_height_cm": KNOWN_HEIGHT_CM,
    "mesh_height_model_units": mesh_height,
    "scale_cm_per_model_unit": scale,
    "hip_landmark_y": hip_y,
    "references": {
        "hip_landmark_plane": describe(landmark_plane),
        "maximum_width_plane": describe(maximum_width_plane),
        "maximum_perimeter_plane": describe(maximum_perimeter_plane),
        "maximum_depth_plane": describe(maximum_depth_plane),
        "weighted_consensus": consensus_data["consensus"],
    },
    "accepted_candidate_band": {
        "score_tolerance": SCORE_TOLERANCE,
        "candidate_count": int(len(accepted)),
        "y_min": float(accepted["y"].min()),
        "y_max": float(accepted["y"].max()),
        "vertical_span_cm": accepted_span_cm,
        "variation_cm": variation,
    },
    "limitations": [
        "A geometric cross-section is not a validated tape measurement.",
        "Hip joint landmarks do not define the maximum hip circumference plane.",
        "Single-view reconstruction may distort body depth and surface shape.",
        "Height calibration assumes reconstructed mesh height equals true stature.",
        "No physical tape-measure reference has been supplied.",
    ],
}

json_path = ROOT / "hip_measurement_profile.json"
csv_path = ROOT / "hip_measurement_profile.csv"
plot_path = ROOT / "hip_measurement_profile.png"

json_path.write_text(json.dumps(report, indent=2))

# Save the complete sampled profile, not only the eight near-best candidates.
df.to_csv(csv_path, index=False)

fig, axes = plt.subplots(3, 1, figsize=(11, 12), sharex=True)

profiles = [
    ("perimeter_cm", "Perimeter (cm)"),
    ("width_cm", "Width (cm)"),
    ("depth_cm", "Depth (cm)"),
]

for ax, (column, label) in zip(axes, profiles):
    ax.plot(df["y"], df[column], linewidth=2, label=label)
    ax.axvspan(
        accepted["y"].min(),
        accepted["y"].max(),
        alpha=0.18,
        label="Near-best candidate band",
    )
    ax.axvline(
        hip_y,
        linestyle=":",
        linewidth=1.5,
        label="Hip landmark level",
    )
    ax.set_ylabel(label)
    ax.grid(True, alpha=0.3)
    ax.legend()

axes[-1].set_xlabel("Vertical position Y (model units)")
fig.suptitle("Hip-region measurement profile")
fig.tight_layout()
fig.savefig(plot_path, dpi=180, bbox_inches="tight")
plt.close(fig)

print("\n" + "=" * 72)
print("HIP MEASUREMENT PROFILE")
print("=" * 72)
print(f"Assumed height: {KNOWN_HEIGHT_CM:.1f} cm")
print(f"Calibration:   {scale:.4f} cm/model unit")
print(f"Hip landmark Y: {hip_y:.6f}")

for name, row in [
    ("HIP LANDMARK PLANE", landmark_plane),
    ("MAXIMUM WIDTH PLANE", maximum_width_plane),
    ("MAXIMUM PERIMETER PLANE", maximum_perimeter_plane),
    ("MAXIMUM DEPTH PLANE", maximum_depth_plane),
]:
    print(f"\n{name}")
    print(f"  Y:         {row['y']:.6f}")
    print(f"  Perimeter: {row['perimeter_cm']:.2f} cm")
    print(f"  Width:     {row['width_cm']:.2f} cm")
    print(f"  Depth:     {row['depth_cm']:.2f} cm")

print("\nACCEPTED CANDIDATE BAND")
print(f"  Candidates: {len(accepted)}")
print(f"  Vertical span: {accepted_span_cm:.2f} cm")

for metric, values in variation.items():
    print(
        f"  {metric}: {values['minimum']:.2f}–"
        f"{values['maximum']:.2f} cm "
        f"(range {values['range']:.2f} cm)"
    )

print("\nSaved:")
print(json_path)
print(csv_path)
print(plot_path)
print("\nStatus: PROVISIONAL GEOMETRIC PROFILE — NOT TAPE-VALIDATED")
print("=" * 72)

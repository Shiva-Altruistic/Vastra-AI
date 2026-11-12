from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

INPUT = ROOT / "hip_plane_candidates.csv"
OUTPUT_CSV = ROOT / "hip_consensus_candidates.csv"
OUTPUT_JSON = ROOT / "hip_consensus_result.json"

SCORE_TOLERANCE = 0.01

df = pd.read_csv(INPUT)

required = {
    "y", "perimeter", "width", "depth", "area",
    "compactness", "center_distance", "total_score"
}
missing = required.difference(df.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

df = df.replace([np.inf, -np.inf], np.nan).dropna(
    subset=list(required)
)

if df.empty:
    raise RuntimeError("No valid candidates found.")

best_score = float(df["total_score"].max())

# Keep candidates whose score is close to the best score.
band = df[
    df["total_score"] >= best_score - SCORE_TOLERANCE
].copy()

# Smooth score weighting; no candidate receives zero weight.
weights = np.exp(
    (band["total_score"].to_numpy() - best_score) / SCORE_TOLERANCE
)
weights /= weights.sum()

metrics = [
    "y", "perimeter", "width", "depth",
    "area", "compactness", "center_distance"
]

consensus = {}

for column in metrics:
    values = band[column].to_numpy(dtype=float)
    consensus[column] = float(np.sum(values * weights))

result = {
    "method": "score_band_weighted_consensus",
    "score_tolerance": SCORE_TOLERANCE,
    "best_individual_score": best_score,
    "candidate_count": int(len(band)),
    "candidate_y_min": float(band["y"].min()),
    "candidate_y_max": float(band["y"].max()),
    "candidate_y_span": float(band["y"].max() - band["y"].min()),
    "consensus": consensus,
    "candidate_score_min": float(band["total_score"].min()),
    "candidate_score_max": float(band["total_score"].max()),
    "interpretation": (
        "Geometric consensus only. Not validated anthropometric accuracy."
    ),
}

band["consensus_weight"] = weights
band.to_csv(OUTPUT_CSV, index=False)

with OUTPUT_JSON.open("w") as f:
    json.dump(result, f, indent=2)

print("\n" + "=" * 65)
print("HIP CONSENSUS PLANE")
print("=" * 65)
print(f"Best individual score:     {best_score:.4f}")
print(f"Score tolerance:           {SCORE_TOLERANCE:.4f}")
print(f"Candidates in band:        {len(band)}")
print(
    f"Candidate Y range:        "
    f"{result['candidate_y_min']:.6f} to "
    f"{result['candidate_y_max']:.6f}"
)
print(f"Vertical span:             {result['candidate_y_span']:.6f}")
print("\nWEIGHTED CONSENSUS")
print(f"Y:                         {consensus['y']:.6f}")
print(f"Perimeter:                 {consensus['perimeter']:.6f}")
print(f"Width:                     {consensus['width']:.6f}")
print(f"Depth:                     {consensus['depth']:.6f}")
print(f"Area:                      {consensus['area']:.6f}")
print(f"Compactness:               {consensus['compactness']:.6f}")
print(f"Centre distance:           {consensus['center_distance']:.6f}")
print("\nOUTPUT FILES")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
print("=" * 65)

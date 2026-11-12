import numpy as np
import json
from pathlib import Path

data = np.load("vastra-evaluation/vastra.npz")

source = data["original_vertices"].astype(np.float64)
target = data["vertices"].astype(np.float64)

# Similarity transform: target = scale * source @ R + translation
src_mean = source.mean(axis=0)
dst_mean = target.mean(axis=0)

X = source - src_mean
Y = target - dst_mean

U, singular, Vt = np.linalg.svd(X.T @ Y)
D = np.eye(3)
D[-1, -1] = np.linalg.det(U @ Vt)

R = U @ D @ Vt
scale = np.sum(singular * np.diag(D)) / np.sum(X * X)
translation = dst_mean - scale * src_mean @ R

predicted = scale * source @ R + translation
errors = np.linalg.norm(predicted - target, axis=1)

report = {
    "scale": float(scale),
    "rotation_matrix": R.tolist(),
    "translation": translation.tolist(),
    "error": {
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "p95": float(np.percentile(errors, 95)),
        "maximum": float(errors.max())
    }
}

out = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
(out / "coordinate_transform_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

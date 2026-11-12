import csv
import json
import numpy as np
import torch
from pathlib import Path

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
NPZ_PATH = ROOT / (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)
OUT = ROOT / "phase3_2/diagnostics"

print("Loading MHR model...")
model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()

print("Loading saved avatar parameters...")
data = np.load(NPZ_PATH)
identity_params = data["shape_params"].astype(np.float32)

buffers = dict(model.named_buffers())

required = [
    "character_torch.mesh.rest_vertices",
    "character_torch.blend_shape.shape_vectors",
]

for key in required:
    if key not in buffers:
        raise RuntimeError(f"Missing model buffer: {key}")

base = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
basis = buffers["character_torch.blend_shape.shape_vectors"].cpu().numpy()

print("\nModel data")
print("Base vertices:", base.shape)
print("Identity basis:", basis.shape)
print("Saved identity coefficients:", identity_params.shape)

if basis.shape != (45, len(base), 3):
    raise RuntimeError("Unexpected identity blendshape dimensions")

# Geometric head proxies. These are not anatomical face masks.
head_masks = {}
for percentile in (88, 92, 95):
    threshold = np.percentile(base[:, 1], percentile)
    head_masks[percentile] = base[:, 1] >= threshold
    print(
        f"Upper {100-percentile}% proxy:",
        int(head_masks[percentile].sum()),
        "vertices; Y threshold:",
        float(threshold),
    )

rows = []

for i in range(basis.shape[0]):
    displacement = basis[i]
    magnitude = np.linalg.norm(displacement, axis=1)

    row = {
        "component": i,
        "saved_coefficient": float(identity_params[i]),
        "whole_body_rms": float(np.sqrt(np.mean(magnitude ** 2))),
        "whole_body_max": float(magnitude.max()),
    }

    for percentile, mask in head_masks.items():
        head_mag = magnitude[mask]
        body_mag = magnitude[~mask]

        head_rms = float(np.sqrt(np.mean(head_mag ** 2)))
        body_rms = float(np.sqrt(np.mean(body_mag ** 2)))

        row[f"head_rms_p{percentile}"] = head_rms
        row[f"body_rms_p{percentile}"] = body_rms
        row[f"head_max_p{percentile}"] = float(head_mag.max())
        row[f"head_body_ratio_p{percentile}"] = (
            head_rms / body_rms if body_rms > 1e-12 else None
        )

    rows.append(row)

# Rank using the 88th-percentile head proxy.
ranked = sorted(
    rows,
    key=lambda r: r["head_rms_p88"],
    reverse=True,
)

csv_path = OUT / "identity_blendshape_influence.csv"
with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(ranked)

report = {
    "analysis": "MHR identity blendshape influence",
    "vertex_count": int(len(base)),
    "identity_component_count": int(basis.shape[0]),
    "head_region_note": (
        "Upper-Y geometric proxy only; not a validated facial segmentation."
    ),
    "proxy_vertex_counts": {
        str(p): int(mask.sum()) for p, mask in head_masks.items()
    },
    "saved_identity_coefficients": identity_params.tolist(),
    "top_15_by_head_rms_p88": [
        {
            "component": r["component"],
            "saved_coefficient": r["saved_coefficient"],
            "head_rms": r["head_rms_p88"],
            "body_rms": r["body_rms_p88"],
            "head_body_ratio": r["head_body_ratio_p88"],
            "head_max": r["head_max_p88"],
        }
        for r in ranked[:15]
    ],
}

json_path = OUT / "identity_blendshape_influence.json"
json_path.write_text(json.dumps(report, indent=2))

print("\nTOP 15 COMPONENTS — HEAD RMS, UPPER 12% PROXY")
print("-" * 86)
print(
    f"{'ID':>3} {'Saved coeff':>12} {'Head RMS':>12} "
    f"{'Body RMS':>12} {'Head/Body':>12} {'Head max':>12}"
)

for r in ranked[:15]:
    ratio = r["head_body_ratio_p88"]
    ratio_text = f"{ratio:.5f}" if ratio is not None else "N/A"
    print(
        f"{r['component']:>3} "
        f"{r['saved_coefficient']:>12.5f} "
        f"{r['head_rms_p88']:>12.6f} "
        f"{r['body_rms_p88']:>12.6f} "
        f"{ratio_text:>12} "
        f"{r['head_max_p88']:>12.6f}"
    )

print("\nRANKING SENSITIVITY ACROSS HEAD PROXIES")
for p in (88, 92, 95):
    top = sorted(
        rows,
        key=lambda r: r[f"head_rms_p{p}"],
        reverse=True,
    )[:10]
    print(f"Upper {100-p}% proxy:", [r["component"] for r in top])

print("\nSaved diagnostic files:")
print(csv_path)
print(json_path)
print("\nAnalysis complete. No model parameters or production GLB modified.")

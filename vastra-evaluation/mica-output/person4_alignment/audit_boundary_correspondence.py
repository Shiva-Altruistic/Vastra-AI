import json
import numpy as np
import pandas as pd
from pathlib import Path

root = Path("vastra-evaluation/mica-output/person4_alignment")
out = root / "MICA_LAPLACIAN_DEFORMATION_V2"

V = np.asarray(
    __import__("trimesh").load(
        root / "mica_head_person4_fresh_aligned.obj",
        force="mesh", process=False
    ).vertices
)

boundary = np.load(
    root / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
).astype(int)

v4 = np.load(root / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz")
targets = np.asarray(v4["anchors"], dtype=float)

if len(boundary) != len(targets):
    raise RuntimeError("Boundary and target counts do not match")

source = V[boundary]

# Cyclic segments: last point connects back to first.
source_next = np.roll(source, -1, axis=0)
target_next = np.roll(targets, -1, axis=0)

source_vec = source_next - source
target_vec = target_next - targets

source_len = np.linalg.norm(source_vec, axis=1) * 1000
target_len = np.linalg.norm(target_vec, axis=1) * 1000

stretch = target_len / np.maximum(source_len, 1e-12)

displacement = targets - source
displacement_mm = np.linalg.norm(displacement, axis=1) * 1000

cosine = np.sum(source_vec * target_vec, axis=1) / np.maximum(
    np.linalg.norm(source_vec, axis=1) *
    np.linalg.norm(target_vec, axis=1), 1e-15
)

angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))

df = pd.DataFrame({
    "boundary_index": np.arange(len(boundary)),
    "mica_vertex_id": boundary,
    "source_segment_mm": source_len,
    "target_segment_mm": target_len,
    "segment_stretch_ratio": stretch,
    "segment_stretch_percent": (stretch - 1) * 100,
    "displacement_mm": displacement_mm,
    "segment_direction_change_deg": angle,
    "source_x": source[:, 0],
    "source_y": source[:, 1],
    "source_z": source[:, 2],
    "target_x": targets[:, 0],
    "target_y": targets[:, 1],
    "target_z": targets[:, 2],
})

df.to_csv(out / "boundary_correspondence_audit.csv", index=False)

report = {
    "boundary_points": int(len(boundary)),
    "source_perimeter_mm": float(source_len.sum()),
    "target_perimeter_mm": float(target_len.sum()),
    "perimeter_ratio": float(target_len.sum() / source_len.sum()),
    "displacement_mm": {
        "mean": float(displacement_mm.mean()),
        "median": float(np.median(displacement_mm)),
        "max": float(displacement_mm.max()),
    },
    "segment_stretch_ratio": {
        "min": float(stretch.min()),
        "median": float(np.median(stretch)),
        "max": float(stretch.max()),
        "segments_over_1_25": int(np.sum(stretch > 1.25)),
        "segments_under_0_75": int(np.sum(stretch < 0.75)),
    },
    "direction_change_degrees": {
        "median": float(np.median(angle)),
        "max": float(angle.max()),
    },
}

with open(out / "boundary_correspondence_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("BOUNDARY CORRESPONDENCE REPORT")
print(json.dumps(report, indent=2))
print("\nLargest displacement points:")
print(df.nlargest(10, "displacement_mm").to_string(index=False))
print("\nLargest segment stretches:")
print(df.nlargest(10, "segment_stretch_ratio").to_string(index=False))
print("\nSaved:", out / "boundary_correspondence_audit.csv")

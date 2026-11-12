import json
import numpy as np
import trimesh
from pathlib import Path

root = Path("vastra-evaluation")
out = root / "mica-output/MICA_INTEGRATION_V1"

data = np.load(root / "vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]

mask = np.load(
    Path("phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy")
).astype(bool)

selected = faces[mask]
edges = np.sort(np.vstack([
    selected[:, [0, 1]],
    selected[:, [1, 2]],
    selected[:, [2, 0]]
]), axis=1)

unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique[counts == 1]
boundary_ids = np.unique(boundary_edges)

mhr_boundary = vertices[boundary_ids]

mica = trimesh.load(
    out / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

closest, distances, triangle_ids = trimesh.proximity.closest_point(
    mica, mhr_boundary
)

report = {
    "boundary_vertex_count": int(len(boundary_ids)),
    "distance_mm": {
        "mean": float(np.mean(distances) * 1000),
        "median": float(np.median(distances) * 1000),
        "p95": float(np.percentile(distances, 95) * 1000),
        "maximum": float(np.max(distances) * 1000),
        "minimum": float(np.min(distances) * 1000)
    },
    "distance_bins_mm": {
        "0_to_2": int(np.sum(distances <= 0.002)),
        "2_to_5": int(np.sum((distances > 0.002) & (distances <= 0.005))),
        "5_to_10": int(np.sum((distances > 0.005) & (distances <= 0.010))),
        "over_10": int(np.sum(distances > 0.010))
    }
}

np.savez_compressed(
    out / "seam_projection.npz",
    mhr_boundary_vertex_ids=boundary_ids,
    mhr_boundary_vertices=mhr_boundary,
    mica_closest_points=closest,
    distances=distances,
    mica_triangle_ids=triangle_ids
)

(out / "seam_measurement_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nSaved seam projection and report.")

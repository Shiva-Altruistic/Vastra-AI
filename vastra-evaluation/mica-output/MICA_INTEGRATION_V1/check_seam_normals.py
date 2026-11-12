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

mhr = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
mica = trimesh.load(out / "mica_head_person4_aligned.obj", force="mesh", process=False)

projection = np.load(out / "seam_projection.npz")
points = projection["mica_closest_points"]
triangle_ids = projection["mica_triangle_ids"]

mhr_normals = mhr.vertex_normals[boundary_ids]
mica_normals = mica.face_normals[triangle_ids]

# Compare absolute orientation first; report signed orientation as well.
dot = np.einsum("ij,ij->i", mhr_normals, mica_normals)
angles = np.degrees(np.arccos(np.clip(dot, -1, 1)))

report = {
    "normal_dot": {
        "mean": float(dot.mean()),
        "minimum": float(dot.min()),
        "maximum": float(dot.max())
    },
    "normal_angle_degrees": {
        "mean": float(angles.mean()),
        "median": float(np.median(angles)),
        "p95": float(np.percentile(angles, 95)),
        "maximum": float(angles.max())
    },
    "orientation_bins": {
        "same_direction_under_45deg": int(np.sum(angles < 45)),
        "45_to_90deg": int(np.sum((angles >= 45) & (angles < 90))),
        "90_to_135deg": int(np.sum((angles >= 90) & (angles < 135))),
        "over_135deg": int(np.sum(angles >= 135))
    }
}

(out / "seam_normal_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

import json
import numpy as np
import trimesh
from pathlib import Path
from collections import defaultdict

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"

data = np.load(ROOT / "vastra.npz")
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

# Build the ordered MHR boundary loop.
adj = defaultdict(list)
for a, b in boundary_edges:
    adj[int(a)].append(int(b))
    adj[int(b)].append(int(a))

if not all(len(v) == 2 for v in adj.values()):
    raise RuntimeError("Boundary is not a simple degree-2 loop.")

start = min(adj)
ordered = [start]
previous = None
current = start

while True:
    candidates = [v for v in adj[current] if v != previous]
    nxt = candidates[0]
    if nxt == start:
        break
    if nxt in ordered:
        raise RuntimeError("Unexpected repeated boundary vertex.")
    ordered.append(nxt)
    previous, current = current, nxt

if len(ordered) != len(adj):
    raise RuntimeError("Boundary traversal did not cover all vertices.")

boundary_points = vertices[ordered]

# Project in native coordinates onto aligned MICA surface.
mica = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

closest, distances, triangle_ids = trimesh.proximity.closest_point(
    mica, boundary_points
)

# Check continuity of projected points in boundary order.
projected_steps = np.linalg.norm(
    np.roll(closest, -1, axis=0) - closest, axis=1
)

# Check correspondence progression across the MICA surface.
triangles = mica.faces[triangle_ids]
unique_triangle_count = len(np.unique(triangle_ids))

report = {
    "boundary_vertices": len(ordered),
    "ordered_loop_closed": True,
    "unique_mica_triangles_hit": int(unique_triangle_count),
    "projection_distance_mm": {
        "mean": float(distances.mean() * 1000),
        "p95": float(np.percentile(distances, 95) * 1000),
        "maximum": float(distances.max() * 1000)
    },
    "projected_loop_step_mm": {
        "mean": float(projected_steps.mean() * 1000),
        "p95": float(np.percentile(projected_steps, 95) * 1000),
        "maximum": float(projected_steps.max() * 1000)
    }
}

np.savez_compressed(
    OUT / "ordered_seam_correspondence.npz",
    mhr_boundary_vertex_ids=np.asarray(ordered, dtype=np.int32),
    mhr_boundary_points=boundary_points,
    mica_projected_points=closest,
    projection_distances=distances,
    mica_triangle_ids=triangle_ids
)

(OUT / "seam_correspondence_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nSaved ordered seam correspondence.")

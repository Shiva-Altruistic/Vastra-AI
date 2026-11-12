import numpy as np
import json
from pathlib import Path
from scipy.spatial import cKDTree

root = Path("vastra-evaluation/mica-output/person4_alignment")
p = root / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

with np.load(p) as z:
    route = z["route_points"].astype(float)
    anchors = z["anchors"].astype(float)
    entry = z["selected_entry_vertices"]
    exit_ = z["selected_exit_vertices"]
    states = z["selected_state_indices"]
    V = z["refined_vertices"].astype(float)
    F = z["refined_faces"].astype(int)

def lengths(P, closed=False):
    Q = np.roll(P, -1, axis=0) if closed else P[1:]
    P0 = P if closed else P[:-1]
    return np.linalg.norm(Q-P0, axis=1) * 1000

seg = lengths(route)
closure = float(np.linalg.norm(route[0]-route[-1])*1000)
route_len = float(seg.sum())

# Map every anchor to its nearest route sample.
tree = cKDTree(route)
anchor_dist, anchor_idx = tree.query(anchors)
anchor_dist_mm = anchor_dist * 1000

# Verify route points lie on the refined surface approximately.
# Nearest refined vertex is a diagnostic, not exact point-to-triangle distance.
surface_tree = cKDTree(V)
surface_dist, surface_idx = surface_tree.query(route)
surface_dist_mm = surface_dist * 1000

# Route sample nearest refined vertices and their adjacency.
edge_set = set()
for tri in F:
    edge_set.add(tuple(sorted((int(tri[0]), int(tri[1])))))
    edge_set.add(tuple(sorted((int(tri[1]), int(tri[2])))))
    edge_set.add(tuple(sorted((int(tri[2]), int(tri[0])))))

edge_set = set(edge_set)
adjacent = []
for i in range(len(surface_idx)-1):
    a, b = int(surface_idx[i]), int(surface_idx[i+1])
    adjacent.append(a == b or tuple(sorted((a,b))) in edge_set)

report = {
    "route_points": int(len(route)),
    "anchors": int(len(anchors)),
    "refined_vertices": int(len(V)),
    "refined_faces": int(len(F)),
    "route_length_mm_open": route_len,
    "endpoint_gap_mm": closure,
    "route_segment_length_mm": {
        "min": float(seg.min()),
        "median": float(np.median(seg)),
        "max": float(seg.max()),
    },
    "anchor_nearest_route_sample_distance_mm": {
        "mean": float(anchor_dist_mm.mean()),
        "max": float(anchor_dist_mm.max()),
    },
    "anchor_nearest_route_sample_indices": anchor_idx.tolist(),
    "anchor_index_order_monotonic": bool(np.all(np.diff(anchor_idx) >= 0)),
    "anchor_distances_mm": anchor_dist_mm.tolist(),
    "route_nearest_surface_vertex_distance_mm": {
        "mean": float(surface_dist_mm.mean()),
        "max": float(surface_dist_mm.max()),
    },
    "consecutive_nearest_surface_vertices_adjacent": int(sum(adjacent)),
    "consecutive_route_pairs": int(len(adjacent)),
    "selected_entry_vertices_shape": list(entry.shape),
    "selected_exit_vertices_shape": list(exit_.shape),
    "selected_state_indices_shape": list(states.shape),
    "entry_vertices": entry.tolist(),
    "exit_vertices": exit_.tolist(),
    "state_indices": states.tolist(),
}

out = root / "CONSTRAINED_SURFACE_PATHS_V4/route_structure_audit.json"
out.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print("\nSaved:", out)

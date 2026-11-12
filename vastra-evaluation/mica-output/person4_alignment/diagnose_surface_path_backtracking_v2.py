import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
SRC = BASE / "CONSTRAINED_SURFACE_PATHS_V2"
DATA = np.load(SRC / "surface_paths_v2.npz")

V = DATA["refined_vertices"]
A = DATA["anchor_points"]
offsets = DATA["segment_offsets"]
node_ids = DATA["segment_node_ids"]

n_vertices = len(V)
n_anchors = len(A)
all_points = np.vstack([V, A])

# Reconstruct ordered path IDs, removing duplicated shared endpoints.
route_ids = []
segment_ranges = []

for i in range(n_anchors):
    ids = node_ids[offsets[i]:offsets[i + 1]].tolist()
    start = len(route_ids)
    route_ids.extend(ids if i == 0 else ids[1:])
    segment_ranges.append({
        "anchor_segment": [i, (i + 1) % n_anchors],
        "route_index_start": start,
        "route_index_end": len(route_ids) - 1,
        "path_node_ids": ids
    })

route_ids = np.asarray(route_ids, dtype=np.int64)
route_points = all_points[route_ids]

# The last route point should close onto the first.
closed = (
    len(route_ids) > 1
    and np.array_equal(route_ids[0], route_ids[-1])
)

# Find repeated graph nodes, excluding the intentional closing point.
occurrences = defaultdict(list)
limit = len(route_ids) - 1 if closed else len(route_ids)

for i, node in enumerate(route_ids[:limit]):
    occurrences[int(node)].append(i)

repeated = []
for node, indices in occurrences.items():
    if len(indices) > 1:
        repeated.append({
            "node_id": node,
            "route_indices": indices,
            "coordinate": all_points[node].tolist(),
            "repeat_count": len(indices)
        })

# Detect immediate reversal: A -> B -> A.
reversals = []
for i in range(1, len(route_ids) - 1):
    if route_ids[i - 1] == route_ids[i + 1]:
        reversals.append({
            "route_indices": [i - 1, i, i + 1],
            "node_ids": route_ids[i - 1:i + 2].tolist(),
            "coordinate_A": all_points[route_ids[i - 1]].tolist(),
            "coordinate_B": all_points[route_ids[i]].tolist()
        })

# Identify which anchor-to-anchor path owns each route edge.
edge_owners = []
for seg in segment_ranges:
    for k in range(
        seg["route_index_start"],
        seg["route_index_end"]
    ):
        edge_owners.append({
            "route_edge_index": k,
            "anchor_segment": seg["anchor_segment"],
            "node_pair": [
                int(route_ids[k]),
                int(route_ids[k + 1])
            ]
        })

edge_lookup = {
    x["route_edge_index"]: x for x in edge_owners
}

# Report pairs of edges that reuse the same undirected graph edge.
edge_uses = defaultdict(list)
for edge in edge_owners:
    pair = tuple(sorted(edge["node_pair"]))
    edge_uses[pair].append(edge)

reused_edges = []
for pair, uses in edge_uses.items():
    if len(uses) > 1:
        reused_edges.append({
            "undirected_edge": list(pair),
            "uses": uses,
            "length_mm": float(
                np.linalg.norm(all_points[pair[0]] - all_points[pair[1]]) * 1000
            )
        })

# Map suspicious route-edge pairs to their anchor segments.
suspect_pairs = []
for i in range(len(route_points) - 1):
    for j in range(i + 2, len(route_points) - 1):
        # Ignore the loop's first/last neighbouring edges.
        if i == 0 and j == len(route_points) - 2:
            continue

        a, b = route_points[i], route_points[i + 1]
        c, d = route_points[j], route_points[j + 1]

        # Shared graph node is an exact topological intersection.
        shared = set([
            int(route_ids[i]), int(route_ids[i + 1])
        ]) & set([
            int(route_ids[j]), int(route_ids[j + 1])
        ])

        if shared:
            suspect_pairs.append({
                "route_edges": [i, j],
                "shared_node_ids": sorted(shared),
                "first_anchor_segment": edge_lookup.get(i, {}).get("anchor_segment"),
                "second_anchor_segment": edge_lookup.get(j, {}).get("anchor_segment")
            })

report = {
    "status": "V2_BACKTRACKING_DIAGNOSTIC",
    "route": {
        "closed": bool(closed),
        "route_node_count": int(len(route_ids)),
        "unique_node_count": int(len(set(route_ids.tolist()))),
        "repeated_node_count": len(repeated)
    },
    "repeated_nodes": repeated,
    "immediate_reversals": reversals,
    "reused_undirected_edges": reused_edges,
    "shared_node_edge_intersections": suspect_pairs,
    "segment_paths": segment_ranges,
    "interpretation": [
        "Repeated nodes may indicate route self-contact or backtracking.",
        "Immediate A-B-A patterns are definite local reversals.",
        "Reused undirected edges indicate overlapping route sections.",
        "This diagnostic does not alter or approve the seam."
    ]
}

out = SRC / "surface_path_v2_backtracking_report.json"
out.write_text(json.dumps(report, indent=2))

print(json.dumps({
    "status": report["status"],
    "route": report["route"],
    "repeated_nodes": repeated,
    "immediate_reversals": reversals,
    "reused_undirected_edges": reused_edges,
    "shared_node_edge_intersections": suspect_pairs,
    "saved_report": str(out)
}, indent=2))

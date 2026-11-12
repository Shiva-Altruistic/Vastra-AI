import json
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import trimesh

BASE = Path("vastra-evaluation/mica-output")
ALIGN = BASE / "person4_alignment"
OUT = ALIGN / "BOUNDARY_RECOVERY_V1"
OUT.mkdir(parents=True, exist_ok=True)

mesh_path = ALIGN / "mica_head_person4_fresh_aligned.obj"
vertices_path = ALIGN / "mica_head_person4_fresh_aligned_vertices.npy"
old_boundary_path = ALIGN / "fresh_mica_boundary_component_1.npy"

V = np.load(vertices_path).astype(np.float64)
mesh = trimesh.load(mesh_path, force="mesh", process=False)
F = np.asarray(mesh.faces, dtype=np.int64)

if len(mesh.vertices) != len(V):
    raise RuntimeError(
        f"Vertex count mismatch: OBJ={len(mesh.vertices)}, NPY={len(V)}. "
        "Cannot safely combine these files."
    )

if F.ndim != 2 or F.shape[1] != 3:
    raise RuntimeError(f"Unexpected face shape: {F.shape}")

if not np.allclose(mesh.vertices, V, atol=1e-6):
    raise RuntimeError(
        "OBJ vertices do not match the aligned NPY vertices. "
        "Cannot safely use OBJ topology with this vertex array."
    )

# Count how many faces use each unique undirected edge.
all_edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])
all_edges = np.sort(all_edges, axis=1)

unique_edges, edge_counts = np.unique(
    all_edges, axis=0, return_counts=True
)

boundary_edges = unique_edges[edge_counts == 1]

if len(boundary_edges) == 0:
    raise RuntimeError("No boundary edges found in the aligned MICA mesh.")

# Construct graph using only true mesh boundary edges.
adj = defaultdict(list)
for a, b in boundary_edges:
    adj[int(a)].append(int(b))
    adj[int(b)].append(int(a))

bad_degree = {
    int(v): len(n)
    for v, n in adj.items()
    if len(n) != 2
}
if bad_degree:
    raise RuntimeError(
        f"Boundary graph is not a collection of closed loops. "
        f"Vertices with degree != 2: {len(bad_degree)}. "
        f"Examples: {list(bad_degree.items())[:10]}"
    )

# Extract connected closed loops.
unvisited = set(adj.keys())
loops = []

while unvisited:
    start = min(unvisited)
    component = set()
    queue = deque([start])

    while queue:
        current = queue.popleft()
        if current in component:
            continue
        component.add(current)
        for neighbor in adj[current]:
            if neighbor not in component:
                queue.append(neighbor)

    unvisited.difference_update(component)

    # Traverse the degree-2 component in edge-connected order.
    # At the starting vertex, choose one of its two directions explicitly.
    first = min(component)
    first_neighbors = sorted(adj[first])

    if len(first_neighbors) != 2:
        raise RuntimeError(
            f"Expected two neighbors at starting vertex {first}, "
            f"found {len(first_neighbors)}"
        )

    ordered = [first, first_neighbors[0]]
    previous = first
    current = first_neighbors[0]

    while True:
        candidates = [n for n in adj[current] if n != previous]

        if len(candidates) != 1:
            raise RuntimeError(
                f"Invalid traversal at vertex {current}: {candidates}"
            )

        nxt = candidates[0]

        if nxt == first:
            break

        if nxt in ordered:
            raise RuntimeError(
                f"Boundary traversal encountered an early cycle at {nxt}"
            )

        ordered.append(nxt)
        previous, current = current, nxt

        if len(ordered) > len(component):
            raise RuntimeError("Boundary traversal exceeded component size.")

    if len(ordered) != len(component):
        raise RuntimeError(
            f"Loop traversal covered {len(ordered)} of {len(component)} vertices."
        )

    ordered = np.asarray(ordered, dtype=np.int64)
    points = V[ordered]
    perimeter = float(
        np.linalg.norm(
            np.roll(points, -1, axis=0) - points,
            axis=1
        ).sum()
    )

    loops.append({
        "indices": ordered,
        "vertex_count": int(len(ordered)),
        "perimeter_mm": perimeter * 1000.0,
        "bounds_min": points.min(axis=0).tolist(),
        "bounds_max": points.max(axis=0).tolist(),
        "centroid": points.mean(axis=0).tolist()
    })

loops.sort(key=lambda x: x["vertex_count"])

report = {
    "source_mesh": str(mesh_path),
    "vertex_count": int(len(V)),
    "face_count": int(len(F)),
    "boundary_edge_count": int(len(boundary_edges)),
    "boundary_loop_count": len(loops),
    "loops": [
        {k: v for k, v in loop.items() if k != "indices"}
        for loop in loops
    ],
    "expected_lower_loop_perimeter_mm": 678.069,
    "selected_loop": None
}

# Select the 30-vertex loop only if it is unambiguous.
matches = [x for x in loops if x["vertex_count"] == 30]

if len(matches) != 1:
    raise RuntimeError(
        f"Expected exactly one 30-vertex loop; found {len(matches)}. "
        "No canonical boundary saved."
    )

selected = matches[0]
perimeter = selected["perimeter_mm"]

# Check against the previously measured natural MICA boundary.
relative_error = abs(perimeter - 678.069) / 678.069

report["selected_loop"] = {
    "vertex_count": selected["vertex_count"],
    "perimeter_mm": perimeter,
    "perimeter_relative_error": relative_error,
    "bounds_min": selected["bounds_min"],
    "bounds_max": selected["bounds_max"],
    "centroid": selected["centroid"]
}

if relative_error > 0.05:
    report["status"] = "BOUNDARY_RECOVERED_BUT_PERIMETER_MISMATCH"
else:
    report["status"] = "BOUNDARY_LOOP_RECOVERED"

ordered_indices = selected["indices"]
ordered_points = V[ordered_indices]

np.save(OUT / "mica_lower_boundary_ordered_indices.npy", ordered_indices)
np.save(OUT / "mica_lower_boundary_ordered_vertices.npy", ordered_points)

# Save a visible diagnostic containing only the ordered loop.
path_edges = np.column_stack([
    np.arange(len(ordered_points)),
    np.roll(np.arange(len(ordered_points)), -1)
])

path_mesh = trimesh.load_path(
    np.array([
        ordered_points[path_edges[:, 0]],
        ordered_points[path_edges[:, 1]]
    ]).transpose(1, 0, 2).reshape(-1, 2, 3)
)

scene = trimesh.Scene()
head = mesh.copy()
head.visual.face_colors = [205, 208, 215, 255]
scene.add_geometry(head, node_name="Person4_MICA_head")

path_visual = trimesh.load_path([
    ordered_points[[i, (i + 1) % len(ordered_points)]]
    for i in range(len(ordered_points))
])
scene.add_geometry(path_visual, node_name="Ordered_MICA_boundary")

scene.export(OUT / "ordered_mica_boundary_diagnostic.glb")

with open(OUT / "boundary_recovery_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
print("\nSaved canonical ordered boundary:")
print(OUT / "mica_lower_boundary_ordered_indices.npy")
print(OUT / "mica_lower_boundary_ordered_vertices.npy")
print(OUT / "ordered_mica_boundary_diagnostic.glb")
print(OUT / "boundary_recovery_report.json")

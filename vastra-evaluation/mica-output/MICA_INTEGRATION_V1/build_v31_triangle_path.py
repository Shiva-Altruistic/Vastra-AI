import numpy as np
import trimesh
import heapq
from collections import defaultdict

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(f"{P}/mica_head_person4_aligned.obj",
                    force="mesh", process=False)
V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)

data = np.load(f"{P}/ordered_seam_correspondence.npz")
points = data["mica_projected_points"]
T = data["mica_triangle_ids"].astype(int)

# Build face adjacency through shared mesh edges.
edge_faces = defaultdict(list)
for fi, tri in enumerate(F):
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        edge_faces[tuple(sorted((int(a), int(b))))].append(fi)

adj = [set() for _ in F]
shared_edge = {}
for edge, faces in edge_faces.items():
    if len(faces) == 2:
        a, b = faces
        adj[a].add(b)
        adj[b].add(a)
        shared_edge[(a, b)] = edge
        shared_edge[(b, a)] = edge

centres = V[F].mean(axis=1)

# Find a locally constrained shortest route between two triangles.
def route_faces(start, goal, target):
    if start == goal:
        return [start]

    # Penalize travel away from the projected seam segment.
    a = points[target]
    b = points[(target + 1) % len(points)]
    ab = b - a
    denom = max(float(ab @ ab), 1e-15)

    def deviation(face):
        q = centres[face]
        t = np.clip(((q-a) @ ab) / denom, 0.0, 1.0)
        return np.linalg.norm(q - (a + t*ab))

    heap = [(0.0, start)]
    cost = {start: 0.0}
    parent = {}

    while heap:
        current_cost, u = heapq.heappop(heap)
        if u == goal:
            break
        if current_cost > cost[u]:
            continue

        for v in adj[u]:
            step = np.linalg.norm(centres[u] - centres[v])
            penalty = 4.0 * deviation(v)
            new_cost = current_cost + step + penalty
            if new_cost < cost.get(v, float("inf")):
                cost[v] = new_cost
                parent[v] = u
                heapq.heappush(heap, (new_cost, v))

    if goal not in parent:
        raise RuntimeError(f"No route between triangles {start} and {goal}")

    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
    return path[::-1]

# Expand the ordered triangle samples into a continuous face sequence.
face_path = []
for i in range(len(T)-1):
    segment = route_faces(int(T[i]), int(T[i+1]), i)
    if not face_path:
        face_path.extend(segment)
    else:
        face_path.extend(segment[1:])

# Include closing segment.
closing = route_faces(int(T[-1]), int(T[0]), len(T)-1)
face_path.extend(closing[1:])

face_path = np.asarray(face_path, dtype=np.int32)

# A seam crossing each face transition uses the shared edge midpoint.
crossings = []
for a, b in zip(face_path[:-1], face_path[1:]):
    edge = shared_edge.get((int(a), int(b)))
    if edge is None:
        raise RuntimeError("Face path contains a non-adjacent transition")
    crossings.append(V[list(edge)].mean(axis=0))

crossings = np.asarray(crossings)

# Diagnostics: path length, repeated faces, and spatial jumps.
steps = np.linalg.norm(np.diff(crossings, axis=0), axis=1) if len(crossings)>1 else []
unique_faces = len(np.unique(face_path))

np.savez_compressed(
    f"{P}/v31_triangle_path_diagnostic.npz",
    face_path=face_path,
    edge_crossings=crossings
)

print("Original seam samples:", len(T))
print("Expanded face path:", len(face_path))
print("Unique faces:", unique_faces)
print("Repeated face visits:", len(face_path)-unique_faces)
print("Crossing points:", len(crossings))
print("Maximum consecutive crossing distance (mm):",
      float(np.max(steps)*1000) if len(steps) else 0)
print("Mean consecutive crossing distance (mm):",
      float(np.mean(steps)*1000) if len(steps) else 0)
print("Saved diagnostic: v31_triangle_path_diagnostic.npz")

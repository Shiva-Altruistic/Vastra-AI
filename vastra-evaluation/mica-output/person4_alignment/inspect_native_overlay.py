import numpy as np
import trimesh
from pathlib import Path
from collections import Counter, deque

ROOT = Path.cwd()

data = np.load(ROOT / "vastra-evaluation/vastra.npz")

vertices = data["original_vertices"]
faces = data["faces"]

mask = np.load(
    ROOT / "phase3_2/diagnostics/full_face_candidate/"
    "full_face_triangle_mask.npy"
)

head = np.load(
    ROOT / "vastra-evaluation/mica-output/person4_alignment/"
    "mica_head_person4_fresh_aligned_vertices.npy"
)

head_obj = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
)

print("=" * 55)
print("MHR BODY AND MICA HEAD DIAGNOSTIC")
print("=" * 55)

# Validate topology
assert len(mask) == len(faces), "Face mask topology mismatch"
assert len(vertices) == len(data["faces"].max(axis=0)) + 1 or len(vertices) == 18439
assert len(head) == len(head_obj.vertices)

remaining_faces = faces[~mask]

body = trimesh.Trimesh(
    vertices=vertices,
    faces=remaining_faces,
    process=False
)

def report(name, mesh):
    print(f"\n{name}")
    print("Vertices:", len(mesh.vertices))
    print("Faces:", len(mesh.faces))
    print("Bounds:", mesh.bounds)
    print("Center:", mesh.vertices.mean(axis=0))
    print("Watertight:", mesh.is_watertight)
    print("Connected components:", len(mesh.split(only_watertight=False)))

report("MHR remaining body", body)

head_mesh = trimesh.Trimesh(
    vertices=head,
    faces=np.asarray(head_obj.faces),
    process=False
)

report("Fresh aligned MICA head", head_mesh)

# Find boundary edges from the remaining MHR mesh
print("\n" + "=" * 55)
print("MHR FACE-MASK BOUNDARY")
print("=" * 55)

all_edges = np.vstack([
    remaining_faces[:, [0, 1]],
    remaining_faces[:, [1, 2]],
    remaining_faces[:, [2, 0]]
])

all_edges = np.sort(all_edges, axis=1)

unique_edges, counts = np.unique(
    all_edges, axis=0, return_counts=True
)

boundary_edges = unique_edges[counts == 1]
boundary_vertices = np.unique(boundary_edges)

print("Boundary edges:", len(boundary_edges))
print("Boundary vertices:", len(boundary_vertices))

if len(boundary_vertices):
    boundary_points = vertices[boundary_vertices]

    print("Boundary bounds:")
    print("Min:", boundary_points.min(axis=0))
    print("Max:", boundary_points.max(axis=0))
    print("Center:", boundary_points.mean(axis=0))

# Count connected boundary loops
adjacency = {}
for a, b in boundary_edges:
    adjacency.setdefault(int(a), set()).add(int(b))
    adjacency.setdefault(int(b), set()).add(int(a))

degrees = Counter(len(v) for v in adjacency.values())

print("Boundary vertex degrees:", dict(degrees))

unvisited = set(adjacency)
loops = []

while unvisited:
    start = next(iter(unvisited))
    queue = deque([start])
    component = set()
    unvisited.remove(start)

    while queue:
        current = queue.popleft()
        component.add(current)

        for neighbor in adjacency[current]:
            if neighbor in unvisited:
                unvisited.remove(neighbor)
                queue.append(neighbor)

    loops.append(component)

print("Boundary connected components:", len(loops))

for i, loop in enumerate(loops):
    ids = np.array(sorted(loop))
    points = vertices[ids]

    print(f"\nBoundary component {i}:")
    print("Vertices:", len(ids))
    print("Bounds min:", points.min(axis=0))
    print("Bounds max:", points.max(axis=0))
    print("Center:", points.mean(axis=0))
    print("All degree 2:", all(len(adjacency[v]) == 2 for v in loop))

# Compare MICA head to the body around the neck
print("\n" + "=" * 55)
print("MICA / MHR NECK PROXIMITY")
print("=" * 55)

from scipy.spatial import cKDTree

tree = cKDTree(vertices)

for label, point in [
    ("MICA chin", head.mean(axis=0) + np.array([0, -0.15, 0])),
    ("MICA lower neck", head.min(axis=0)),
    ("MICA neck center", np.array([-0.005, -1.70, -0.20]))
]:
    distance, index = tree.query(point)
    print(label)
    print("Reference:", point)
    print("Nearest MHR vertex:", vertices[index])
    print("Distance (mm):", distance * 1000)

print("\nDiagnostic completed. No source geometry modified.")

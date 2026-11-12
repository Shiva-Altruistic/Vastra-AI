import numpy as np
import trimesh
from collections import defaultdict

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{P}/mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)
V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)

d = np.load(f"{P}/v31_triangle_path_diagnostic.npz")
path = d["face_path"].tolist()

# Preserve the closed path while cancelling immediate A-B-A backtracks.
stack = []
for face in path:
    stack.append(int(face))
    while len(stack) >= 3 and stack[-1] == stack[-3]:
        stack.pop()
        stack.pop()

if stack[0] != stack[-1]:
    raise RuntimeError("Simplification broke loop closure")

# Rebuild shared-edge crossings.
edge_to_faces = defaultdict(list)
for fi, tri in enumerate(F):
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        edge_to_faces[tuple(sorted((int(a), int(b))))].append(fi)

shared = {}
for edge, faces in edge_to_faces.items():
    if len(faces) == 2:
        a, b = faces
        shared[(a, b)] = edge
        shared[(b, a)] = edge

crossings = []
for a, b in zip(stack[:-1], stack[1:]):
    edge = shared.get((a, b))
    if edge is None:
        raise RuntimeError(f"Invalid face transition: {a} -> {b}")
    crossings.append(V[list(edge)].mean(axis=0))

crossings = np.asarray(crossings)
unique, counts = np.unique(np.asarray(stack[:-1]), return_counts=True)
repeated = unique[counts > 1]

np.savez_compressed(
    f"{P}/v31_triangle_path_simplified.npz",
    face_path=np.asarray(stack, dtype=np.int32),
    edge_crossings=crossings
)

print("Original face path:", len(path))
print("Simplified face path:", len(stack))
print("Cancelled transitions:", len(path)-len(stack))
print("Unique faces:", len(unique))
print("Repeated faces excluding closure:", len(repeated))
print("Repeated face IDs:", repeated.tolist())
print("Crossings:", len(crossings))
print("Closing segment length (mm):",
      float(np.linalg.norm(crossings[-1]-crossings[0])*1000))
print("Saved: v31_triangle_path_simplified.npz")

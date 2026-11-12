import numpy as np

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mhr = np.load("vastra-evaluation/vastra.npz")
seam = np.load(f"{ROOT}/ordered_seam_correspondence.npz")

V = mhr["vertices"]
F = mhr["faces"]
mask = np.load(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
).astype(bool)

body_faces = F[~mask]
ids = seam["mhr_boundary_vertex_ids"].astype(int)

# All edges on the remaining MHR surface.
edges = np.vstack([
    body_faces[:, [0, 1]],
    body_faces[:, [1, 2]],
    body_faces[:, [2, 0]]
])
edges = np.sort(edges, axis=1)
unique, counts = np.unique(edges, axis=0, return_counts=True)
boundary_edges = unique[counts == 1]

edge_set = {tuple(e) for e in boundary_edges}

forward = 0
backward = 0
missing = []

for i in range(len(ids)):
    a = int(ids[i])
    b = int(ids[(i + 1) % len(ids)])
    if tuple(sorted((a, b))) in edge_set:
        forward += 1
    else:
        missing.append((a, b))

reverse_ids = ids[::-1]
for i in range(len(reverse_ids)):
    a = int(reverse_ids[i])
    b = int(reverse_ids[(i + 1) % len(reverse_ids)])
    if tuple(sorted((a, b))) in edge_set:
        backward += 1

print("Ordered MHR seam:")
print("  Vertex count:", len(ids))
print("  Consecutive actual boundary edges:", forward, "/", len(ids))
print("  Reverse traversal actual boundary edges:", backward, "/", len(ids))
print("  Missing forward edges:", len(missing))
if missing:
    print("  First missing pairs:", missing[:10])

print("\nMHR seam direction:")
if forward == len(ids):
    print("  ORDERED SEAM IS A VALID FORWARD MHR BOUNDARY LOOP")
elif backward == len(ids):
    print("  ORDERED SEAM IS A VALID REVERSED MHR BOUNDARY LOOP")
else:
    print("  ORDERED SEAM DOES NOT DIRECTLY FOLLOW THE MHR BOUNDARY")

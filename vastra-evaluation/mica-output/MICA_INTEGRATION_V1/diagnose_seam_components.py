import numpy as np
import trimesh

from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from collections import Counter

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

mesh = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

V = np.asarray(mesh.vertices, dtype=np.float64)
F = np.asarray(mesh.faces, dtype=np.int64)

data = np.load(OUT / "ordered_seam_correspondence.npz")
P = data["mica_projected_points"].astype(np.float64)
T = data["mica_triangle_ids"].astype(np.int64)

print("========== FACE CONNECTED COMPONENTS ==========")

adj = np.asarray(mesh.face_adjacency, dtype=np.int64)

rows = np.concatenate([adj[:, 0], adj[:, 1]])
cols = np.concatenate([adj[:, 1], adj[:, 0]])

graph = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(len(F), len(F))
).tocsr()

component_count, face_labels = connected_components(
    graph,
    directed=False
)

component_sizes = Counter(face_labels.tolist())

print("Total face components:", component_count)
print("Component face counts:", component_sizes.most_common())

assigned_labels = face_labels[T]
print("Assigned seam triangle components:", Counter(assigned_labels.tolist()))

print("\n========== NINE DISCONNECTED TRANSITIONS ==========")

for i in range(len(T)):
    j = (i + 1) % len(T)

    tri_a = F[T[i]]
    tri_b = F[T[j]]

    common = len(set(tri_a.tolist()) & set(tri_b.tolist()))

    if common == 0:
        point_gap = np.linalg.norm(P[j] - P[i]) * 1000

        centroid_a = V[tri_a].mean(axis=0)
        centroid_b = V[tri_b].mean(axis=0)
        centroid_gap = np.linalg.norm(centroid_b - centroid_a) * 1000

        print(
            f"Transition {i:3d}->{j:3d} | "
            f"triangles {T[i]}->{T[j]} | "
            f"components {face_labels[T[i]]}->{face_labels[T[j]]} | "
            f"point gap {point_gap:.3f} mm | "
            f"centroid gap {centroid_gap:.3f} mm"
        )

print("\n========== COMPONENT CHANGES ALONG SEAM ==========")

changes = []

for i in range(len(T)):
    j = (i + 1) % len(T)

    if face_labels[T[i]] != face_labels[T[j]]:
        changes.append((
            i,
            j,
            int(face_labels[T[i]]),
            int(face_labels[T[j]])
        ))

print("Component-changing transitions:", len(changes))
for item in changes:
    print(item)

print("\n========== SEAM COMPONENT RUNS ==========")

runs = []
start = 0

for i in range(1, len(T)):
    if face_labels[T[i]] != face_labels[T[i-1]]:
        runs.append((start, i-1, int(face_labels[T[i-1]])))
        start = i

runs.append((start, len(T)-1, int(face_labels[T[-1]])))

for run in runs:
    print(
        f"Samples {run[0]}-{run[1]} "
        f"=> component {run[2]}"
    )

print("\nRead-only analysis. No mesh or correspondence files modified.")

import numpy as np
import trimesh
from pathlib import Path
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

print("NPZ keys:", data.files)

P = data["mica_projected_points"].astype(np.float64)
T = data["mica_triangle_ids"].astype(np.int64)

assert len(P) == len(T) == 178
assert T.min() >= 0 and T.max() < len(F)

print("\n========== PROJECTED POINT CONTINUITY ==========")

closed_points = np.vstack([P, P[0]])
steps = np.linalg.norm(np.diff(closed_points, axis=0), axis=1)

print("Point count:", len(P))
print("Mean consecutive spacing (mm):", steps.mean() * 1000)
print("Median spacing (mm):", np.median(steps) * 1000)
print("95th percentile spacing (mm):", np.percentile(steps, 95) * 1000)
print("Maximum spacing (mm):", steps.max() * 1000)
print("Closing spacing (mm):", steps[-1] * 1000)
print("Minimum spacing (mm):", steps.min() * 1000)

print("\n========== TRIANGLE ASSIGNMENT ==========")

triangle_counts = Counter(T.tolist())

print("Unique triangles:", len(triangle_counts))
print("Repeated triangle IDs:", sum(v > 1 for v in triangle_counts.values()))
print("Most repeated triangles:", triangle_counts.most_common(15))

triangle_points = V[F[T]]

# Compute barycentric coordinates for every projected point.
barycentric = []
reconstruction_errors = []

for point, tri in zip(P, triangle_points):
    a, b, c = tri

    v0 = b - a
    v1 = c - a
    v2 = point - a

    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)

    denom = d00 * d11 - d01 * d01

    if abs(denom) < 1e-15:
        barycentric.append([np.nan] * 3)
        reconstruction_errors.append(np.nan)
        continue

    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    u = 1.0 - v - w

    reconstructed = u * a + v * b + w * c

    barycentric.append([u, v, w])
    reconstruction_errors.append(
        np.linalg.norm(reconstructed - point)
    )

B = np.asarray(barycentric)
E = np.asarray(reconstruction_errors)

print("\n========== BARYCENTRIC VALIDATION ==========")
print("Mean point-to-triangle-plane error (mm):", np.nanmean(E) * 1000)
print("Maximum point-to-triangle-plane error (mm):", np.nanmax(E) * 1000)
print("Minimum barycentric coordinate:", np.nanmin(B))
print("Maximum barycentric coordinate:", np.nanmax(B))
print("Points inside assigned triangles:", int(np.sum(np.all(B >= -1e-6, axis=1))))
print("Points outside assigned triangles:", int(np.sum(np.any(B < -1e-6, axis=1))))

print("\n========== CONSECUTIVE TRIANGLE CONNECTIVITY ==========")

shared_vertex_counts = []
same_triangle = 0
edge_adjacent = 0
vertex_only_adjacent = 0
disconnected = []

for i in range(len(T)):
    j = (i + 1) % len(T)

    if T[i] == T[j]:
        same_triangle += 1
        shared_vertex_counts.append(3)
        continue

    common = len(set(F[T[i]].tolist()) & set(F[T[j]].tolist()))
    shared_vertex_counts.append(common)

    if common == 2:
        edge_adjacent += 1
    elif common == 1:
        vertex_only_adjacent += 1
    else:
        disconnected.append((i, int(T[i]), int(T[j]), common))

print("Same-triangle transitions:", same_triangle)
print("Edge-adjacent transitions:", edge_adjacent)
print("Vertex-only transitions:", vertex_only_adjacent)
print("Disconnected transitions:", len(disconnected))
print("Disconnected examples:", disconnected[:20])

print("\n========== LARGEST POINT GAPS ==========")

for i in np.argsort(steps)[-10:][::-1]:
    print(
        f"Segment {i:3d} -> {(i+1)%len(P):3d}: "
        f"{steps[i]*1000:.3f} mm | "
        f"triangles {T[i]} -> {T[(i+1)%len(T)]}"
    )

print("\n========== RESULT ==========")

if len(disconnected) == 0 and np.all(B >= -1e-6):
    print("ASSIGNED TRIANGLES ARE CONTINUOUSLY CONNECTED.")
else:
    print("REVIEW REQUIRED: triangle transitions or assignments need inspection.")

print("Read-only diagnostic. No geometry or original assets modified.")

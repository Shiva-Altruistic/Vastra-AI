import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path.cwd()

data = np.load(ROOT / "vastra-evaluation/vastra.npz")
vertices = data["original_vertices"]

mica = np.load(
    ROOT / "vastra-evaluation/mica-output/person4_alignment/"
    "mica_head_person4_fresh_aligned_vertices.npy"
)

# Candidate MICA neck boundary
ids = np.load(
    ROOT / "vastra-evaluation/mica-output/person4_alignment/"
    "fresh_mica_boundary_component_1.npy"
)

mica_loop = mica[ids]

print("=" * 60)
print("MICA CANDIDATE NECK OPENING")
print("=" * 60)
print("Bounds:", mica_loop.min(axis=0), mica_loop.max(axis=0))
print("Center:", mica_loop.mean(axis=0))

print("\n" + "=" * 60)
print("MHR HORIZONTAL CROSS-SECTIONS")
print("=" * 60)

# Sample native MHR body at multiple y coordinates.
for y in np.arange(-1.55, -1.15, 0.025):
    band = vertices[np.abs(vertices[:, 1] - y) < 0.0125]

    if len(band) < 10:
        continue

    center = band[:, [0, 2]].mean(axis=0)
    extent = np.ptp(band[:, [0, 2]], axis=0)

    print(
        f"y={y:.4f} | "
        f"points={len(band):4d} | "
        f"center_xz={center} | "
        f"extent_xz={extent}"
    )

# Nearest MHR surface vertices to MICA candidate loop.
tree = cKDTree(vertices)
distances, nearest = tree.query(mica_loop)

print("\n" + "=" * 60)
print("MICA LOOP TO MHR SURFACE DISTANCE")
print("=" * 60)
print("Mean (mm):", distances.mean() * 1000)
print("Median (mm):", np.median(distances) * 1000)
print("95th percentile (mm):", np.percentile(distances, 95) * 1000)
print("Maximum (mm):", distances.max() * 1000)

print("\nNearest MHR points:")
for i in np.argsort(distances)[::max(1, len(distances)//8)]:
    print(
        "MICA:", mica_loop[i],
        "MHR:", vertices[nearest[i]],
        "distance_mm:", distances[i] * 1000
    )

print("\nNo geometry modified.")

import numpy as np
import trimesh
import json
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(ROOT / "vastra-evaluation/vastra.npz")

vertices = data["original_vertices"]
faces = data["faces"]

mica = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)

mica_ids = np.load(
    OUT / "fresh_mica_boundary_component_1.npy"
)

mica_loop = mica[mica_ids]

body = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

print("=" * 65)
print("MHR NECK CONTOUR EXTRACTION")
print("=" * 65)

print("MICA candidate loop vertices:", len(mica_loop))
print("MICA loop center:", mica_loop.mean(axis=0))
print("MICA loop perimeter:", np.linalg.norm(
    np.roll(mica_loop, -1, axis=0) - mica_loop,
    axis=1
).sum())

results = []

# Search around the MICA candidate opening.
for y in np.arange(-1.50, -1.375, 0.005):
    section = body.section(
        plane_origin=[0, y, 0],
        plane_normal=[0, 1, 0]
    )

    if section is None:
        continue

    paths = section.discrete

    for j, contour in enumerate(paths):
        contour = np.asarray(contour)

        if len(contour) < 8:
            continue

        closed = np.linalg.norm(contour[0] - contour[-1]) < 1e-5

        if not closed:
            continue

        contour = contour[:-1]

        tree = cKDTree(contour)
        distances, _ = tree.query(mica_loop)

        perimeter = np.linalg.norm(
            np.roll(contour, -1, axis=0) - contour,
            axis=1
        ).sum()

        extent = np.ptp(contour, axis=0)

        result = {
            "y": float(y),
            "contour_index": int(j),
            "vertices": int(len(contour)),
            "perimeter": float(perimeter),
            "extent_x": float(extent[0]),
            "extent_z": float(extent[2]),
            "mean_mica_distance": float(distances.mean()),
            "median_mica_distance": float(np.median(distances)),
            "p95_mica_distance": float(np.percentile(distances, 95)),
            "max_mica_distance": float(distances.max())
        }

        results.append(result)

if not results:
    raise RuntimeError("No closed MHR contours found in search interval")

results.sort(key=lambda r: r["mean_mica_distance"])

print("\nBest matching closed contours:")

for r in results[:15]:
    print(
        f"y={r['y']:.4f} | "
        f"points={r['vertices']:4d} | "
        f"perimeter={r['perimeter']*1000:.1f} mm | "
        f"mean={r['mean_mica_distance']*1000:.2f} mm | "
        f"median={r['median_mica_distance']*1000:.2f} mm | "
        f"p95={r['p95_mica_distance']*1000:.2f} mm"
    )

with open(OUT / "mhr_neck_contour_search.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved:", OUT / "mhr_neck_contour_search.json")
print("No original geometry modified.")

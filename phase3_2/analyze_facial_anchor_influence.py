import csv
import numpy as np
import torch
from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

ROOT = Path.cwd()
MODEL_PATH = ROOT / "checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt"
OUT = ROOT / "phase3_2/diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

# These indices are the previously mapped facial anchors.
ANCHORS = {
    "nose": 2767,
    "left_eye": 1734,
    "right_eye": 4620,
    "left_ear": 330,
    "right_ear": 3120,
}

print("Loading MHR model...")
model = torch.jit.load(str(MODEL_PATH), map_location="cpu").eval()
buffers = dict(model.named_buffers())

vertices = buffers["character_torch.mesh.rest_vertices"].cpu().numpy()
faces = buffers["character_torch.mesh.faces"].cpu().numpy()
basis = buffers["character_torch.blend_shape.shape_vectors"].cpu().numpy()

n = len(vertices)

if basis.shape != (45, n, 3):
    raise RuntimeError(f"Unexpected identity basis shape: {basis.shape}")

if max(ANCHORS.values()) >= n:
    raise RuntimeError("An anchor index is outside the mesh")

print("Vertices:", n)
print("Faces:", len(faces))
print("Identity components:", len(basis))

# Build an undirected mesh-edge graph with native MHR edge lengths.
edges = np.vstack([
    faces[:, [0, 1]],
    faces[:, [1, 2]],
    faces[:, [2, 0]],
])
edges = np.sort(edges, axis=1)
edges = np.unique(edges, axis=0)

lengths = np.linalg.norm(
    vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1
)

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
weights = np.concatenate([lengths, lengths])

graph = coo_matrix(
    (weights, (rows, cols)), shape=(n, n)
).tocsr()

print("\nCalculating geodesic distances from facial anchors...")
distances = {}

for name, index in ANCHORS.items():
    distances[name] = dijkstra(
        graph, directed=False, indices=index
    )
    print(
        f"{name:>10}: vertex={index}, "
        f"reachable={np.isfinite(distances[name]).sum()}"
    )

# Local geodesic neighborhoods in native MHR units.
# MHR native units are approximately centimetres in this model.
radii = (3.0, 4.0, 5.0, 6.0)

regions = {}

for radius in radii:
    regions[f"central_face_r{radius:g}"] = (
        (distances["nose"] <= radius)
        | (distances["left_eye"] <= radius)
        | (distances["right_eye"] <= radius)
    )

    regions[f"eye_nose_r{radius:g}"] = (
        (distances["nose"] <= radius)
        | (distances["left_eye"] <= radius)
        | (distances["right_eye"] <= radius)
    )

    regions[f"left_eye_r{radius:g}"] = distances["left_eye"] <= radius
    regions[f"right_eye_r{radius:g}"] = distances["right_eye"] <= radius
    regions[f"nose_r{radius:g}"] = distances["nose"] <= radius

    regions[f"ear_region_r{radius:g}"] = (
        (distances["left_ear"] <= radius)
        | (distances["right_ear"] <= radius)
    )

print("\nRegion sizes:")
for name, mask in regions.items():
    print(f"{name:>24}: {int(mask.sum())} vertices")

# Measure each component's displacement in each local region.
results = []

for component in range(45):
    displacement = np.linalg.norm(basis[component], axis=1)

    for region_name, mask in regions.items():
        count = int(mask.sum())
        if count == 0:
            continue

        values = displacement[mask]
        results.append({
            "component": component,
            "region": region_name,
            "vertex_count": count,
            "rms_displacement": float(np.sqrt(np.mean(values ** 2))),
            "mean_displacement": float(np.mean(values)),
            "max_displacement": float(np.max(values)),
        })

csv_path = OUT / "facial_anchor_component_influence.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

# Summarize the most influential components in the central face.
print("\nTOP COMPONENTS BY CENTRAL FACE INFLUENCE")
print("-" * 78)

for radius in radii:
    region_name = f"central_face_r{radius:g}"
    selected = [
        r for r in results if r["region"] == region_name
    ]
    selected.sort(
        key=lambda r: r["rms_displacement"], reverse=True
    )

    print(f"\n{region_name} ({selected[0]['vertex_count']} vertices)")
    print(f"{'ID':>4} {'RMS':>14} {'Mean':>14} {'Maximum':>14}")

    for r in selected[:12]:
        print(
            f"{r['component']:>4} "
            f"{r['rms_displacement']:>14.6f} "
            f"{r['mean_displacement']:>14.6f} "
            f"{r['max_displacement']:>14.6f}"
        )

print("\nTOP COMPONENTS BY INDIVIDUAL FACIAL REGION")
print("-" * 78)

for region_name in (
    "nose_r4",
    "left_eye_r4",
    "right_eye_r4",
    "ear_region_r4",
):
    selected = [
        r for r in results if r["region"] == region_name
    ]
    selected.sort(
        key=lambda r: r["rms_displacement"], reverse=True
    )

    print(f"\n{region_name}")
    for r in selected[:8]:
        print(
            f"Component {r['component']:>2}: "
            f"RMS={r['rms_displacement']:.6f}, "
            f"max={r['max_displacement']:.6f}"
        )

print("\nSaved:", csv_path)
print("No model parameters or production GLB modified.")

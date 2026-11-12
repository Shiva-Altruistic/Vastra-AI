import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from pathlib import Path
import json

NPZ = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)
GLB = "avatar-viewer/public/models/person_3_rigged.glb"

data = np.load(NPZ)
mesh = trimesh.load(GLB, force="mesh", process=False)

v = np.asarray(mesh.vertices)
f = np.asarray(mesh.faces)
kp = np.asarray(data["pred_keypoints_3d"])
cam = np.asarray(data["camera_translation"]).reshape(3)
C = np.diag([1.0, -1.0, -1.0])

anchors = (kp[:5] + cam) @ C
names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]

tree = cKDTree(v)
_, indices = tree.query(anchors)
indices = indices.astype(int)

# Build an undirected weighted mesh-edge graph.
edges = np.vstack([
    f[:, [0, 1]],
    f[:, [1, 2]],
    f[:, [2, 0]]
])
edges.sort(axis=1)
edges = np.unique(edges, axis=0)

lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)

rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])
weights = np.concatenate([lengths, lengths])

graph = coo_matrix(
    (weights, (rows, cols)),
    shape=(len(v), len(v))
).tocsr()

# Surface distances from each facial anchor.
distances = dijkstra(
    graph,
    directed=False,
    indices=indices
)

print("========== GEODESIC DISTANCES ==========")
for i, name in enumerate(names):
    print(f"\nFrom {name}:")
    for j, other in enumerate(names):
        print(f"  to {other}: {distances[i, indices[j]]:.6f}")

print("\n========== LOCAL SURFACE REGIONS ==========")
report = {}

for radius in [0.05, 0.10, 0.15, 0.20, 0.25]:
    mask = distances[0] <= radius
    selected = v[mask]

    report[str(radius)] = {
        "vertex_count": int(mask.sum()),
        "bounds_min": selected.min(axis=0).tolist(),
        "bounds_max": selected.max(axis=0).tolist()
    }

    print(
        f"Within {radius:.2f} of nose: "
        f"{mask.sum()} vertices"
    )
    print("  bounds min:", selected.min(axis=0))
    print("  bounds max:", selected.max(axis=0))

output = Path("phase3_2/diagnostics")
output.mkdir(parents=True, exist_ok=True)

with open(output / "face_geodesic_report.json", "w") as fp:
    json.dump(report, fp, indent=2)

print("\nSaved: phase3_2/diagnostics/face_geodesic_report.json")

from pathlib import Path
import numpy as np
import igl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
ARTIFACT = ROOT / "mica_head_surface_cut_candidate_v2.npz"

data = np.load(ARTIFACT)

V = data["vertices"]
F = data["faces"]
index_map = data["index_map"]

print("\n=== INPUT ===")
print("Vertices:", V.shape)
print("Faces:", F.shape)
print("Index map:", index_map.shape)
print("Available arrays:", data.files)

# Build vertex connectivity from mesh edges.
edges = np.vstack([
    F[:, [0, 1]],
    F[:, [1, 2]],
    F[:, [2, 0]]
])
rows = np.concatenate([edges[:, 0], edges[:, 1]])
cols = np.concatenate([edges[:, 1], edges[:, 0]])

adjacency = coo_matrix(
    (np.ones(len(rows)), (rows, cols)),
    shape=(len(V), len(V))
).tocsr()

n_components, vertex_labels = connected_components(
    adjacency, directed=False
)

face_labels = vertex_labels[F[:, 0]]
face_counts = np.bincount(face_labels, minlength=n_components)

print("\n=== CONNECTED SURFACE REGIONS ===")
for cid in range(n_components):
    vids = np.where(vertex_labels == cid)[0]
    points = V[vids]

    print(f"\nComponent {cid}")
    print("  Vertices:", len(vids))
    print("  Faces:", int(face_counts[cid]))
    print("  Centroid:", np.round(points.mean(axis=0), 6))
    print("  Min XYZ:", np.round(points.min(axis=0), 6))
    print("  Max XYZ:", np.round(points.max(axis=0), 6))

# Get boundary loops and sort by size.
loops = [np.asarray(x, dtype=int) for x in igl.boundary_loop_all(F)]
loops.sort(key=len, reverse=True)

print("\n=== BOUNDARY LOOP ANATOMICAL DIAGNOSTICS ===")

large_loops = []

for i, loop in enumerate(loops):
    points = V[loop]
    labels = np.unique(vertex_labels[loop])

    print(f"\nLoop {i}")
    print("  Vertex count:", len(loop))
    print("  Adjacent component IDs:", labels.tolist())
    print("  Centroid:", np.round(points.mean(axis=0), 6))
    print("  Min XYZ:", np.round(points.min(axis=0), 6))
    print("  Max XYZ:", np.round(points.max(axis=0), 6))
    print("  Original vertex IDs sample:",
          index_map[loop[:10]].tolist())

    if len(loop) == 106:
        large_loops.append((i, loop, labels))

if len(large_loops) != 2:
    raise RuntimeError(
        f"Expected exactly two 106-vertex loops; found {len(large_loops)}"
    )

# Compare duplicated seam boundaries through original vertex IDs.
(i0, loop0, labels0), (i1, loop1, labels1) = large_loops

source0 = index_map[loop0]
source1 = index_map[loop1]

shared_ids = np.intersect1d(source0, source1)

print("\n=== DUPLICATED SEAM CORRESPONDENCE ===")
print("Loop IDs:", i0, i1)
print("Loop 0 component:", labels0.tolist())
print("Loop 1 component:", labels1.tolist())
print("Shared original vertex IDs:", len(shared_ids))

# For each original ID shared by both loops, compare 3D positions.
if len(shared_ids):
    map0 = {int(s): int(v) for s, v in zip(source0, loop0)}
    map1 = {int(s): int(v) for s, v in zip(source1, loop1)}

    distances = np.array([
        np.linalg.norm(V[map0[int(s)]] - V[map1[int(s)]])
        for s in shared_ids
    ])

    print("Paired seam distance mean:", float(distances.mean()))
    print("Paired seam distance max:", float(distances.max()))
else:
    print("No shared source IDs; inspect index_map semantics before pairing.")

# Render the four components in different colours.
colors = ["tomato", "royalblue", "lightgray", "gold", "purple", "green"]

fig = plt.figure(figsize=(16, 8))

for plot_index, (elev, azim, label) in enumerate([
    (10, -90, "Front / near-front view"),
    (10, 90, "Rear view")
], start=1):
    ax = fig.add_subplot(1, 2, plot_index, projection="3d")

    for cid in range(n_components):
        component_faces = F[face_labels == cid]
        if len(component_faces) == 0:
            continue

        mesh_faces = V[component_faces]
        collection = Poly3DCollection(
            mesh_faces,
            facecolor=colors[cid % len(colors)],
            edgecolor="none",
            alpha=0.9
        )
        ax.add_collection3d(collection)

    # Mark the two seam loops.
    ax.scatter(
        *V[loop0].T,
        color="black",
        s=8,
        label=f"Loop {i0} (106)"
    )
    ax.scatter(
        *V[loop1].T,
        color="lime",
        s=8,
        label=f"Loop {i1} (106)"
    )

    ax.set_title(label)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=elev, azim=azim)
    ax.legend()

    mins = V.min(axis=0)
    maxs = V.max(axis=0)
    center = (mins + maxs) / 2
    radius = (maxs - mins).max() / 2

    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)

plt.tight_layout()
output = ROOT / "seam_region_diagnostic.png"
plt.savefig(output, dpi=180)
print("\nSaved visualization:", output)

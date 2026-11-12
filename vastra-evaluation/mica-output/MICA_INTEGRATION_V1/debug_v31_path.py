import numpy as np
import trimesh
from scipy.spatial import cKDTree

OUT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mesh = trimesh.load(
    f"{OUT}/mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

V = np.asarray(mesh.vertices)
F = np.asarray(mesh.faces)

seam = np.load(f"{OUT}/ordered_seam_correspondence.npz")
P = seam["mica_projected_points"]
T = seam["mica_triangle_ids"]

anchors = []
for p, tid in zip(P, T):
    tri = F[int(tid)]
    anchors.append(int(tri[np.argmin(np.linalg.norm(V[tri] - p, axis=1))]))

anchors = np.asarray(anchors)

print("Seam points:", len(P))
print("Unique anchors:", len(np.unique(anchors)))
print("Repeated anchor count:", len(anchors) - len(np.unique(anchors)))
print("Consecutive identical anchors:", int(np.sum(anchors[:-1] == anchors[1:])))
print("First 30 anchors:", anchors[:30].tolist())
print("MICA connected components:", len(mesh.split(only_watertight=False)))

tree = cKDTree(V)
dist, _ = tree.query(P)
print("Projection-to-nearest-vertex distance:")
print("Mean:", float(dist.mean()))
print("Maximum:", float(dist.max()))

print("Anchor sequence segment lengths:")
lengths = np.linalg.norm(
    V[anchors] - np.roll(V[anchors], -1, axis=0), axis=1
)
print("Mean:", float(lengths.mean()))
print("Maximum:", float(lengths.max()))
print("Minimum:", float(lengths.min()))

import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
from trimesh.intersections import mesh_plane

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

data = np.load(ROOT / "vastra-evaluation/vastra.npz")
mhr = trimesh.Trimesh(
    vertices=data["original_vertices"],
    faces=data["faces"],
    process=False
)

mica_vertices = np.load(
    OUT / "mica_head_person4_fresh_aligned_vertices.npy"
)
mica_faces = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
).faces

mica = trimesh.Trimesh(
    vertices=mica_vertices,
    faces=mica_faces,
    process=False
)

# Order MICA's natural lower boundary.
ids = np.load(OUT / "fresh_mica_boundary_component_1.npy")
allowed = set(map(int, ids))

edges = np.vstack([
    mica_faces[:, [0, 1]],
    mica_faces[:, [1, 2]],
    mica_faces[:, [2, 0]]
])
edges = np.sort(edges, axis=1)
unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

boundary_edges = [
    (int(a), int(b))
    for (a, b), count in zip(unique_edges, counts)
    if count == 1 and int(a) in allowed and int(b) in allowed
]

adj = {}
for a, b in boundary_edges:
    adj.setdefault(a, []).append(b)
    adj.setdefault(b, []).append(a)

if any(len(adj.get(v, [])) != 2 for v in allowed):
    raise RuntimeError("MICA boundary is not a single closed loop.")

start = min(allowed)
ordered = [start]
previous = None
current = start

while True:
    nxt = next(v for v in adj[current] if v != previous)
    if nxt == start:
        break
    if nxt in ordered:
        raise RuntimeError("Repeated vertex in MICA boundary.")
    ordered.append(nxt)
    previous, current = current, nxt

if len(ordered) != len(allowed):
    raise RuntimeError("Incomplete MICA boundary ordering.")

mica_loop = mica_vertices[np.asarray(ordered)]

def perimeter(points):
    return float(np.linalg.norm(
        np.roll(points, -1, axis=0) - points,
        axis=1
    ).sum())

# Reconstruct the same PCA plane used in the previous diagnostic.
center = mica_loop.mean(axis=0)
centered = mica_loop - center
eigenvalues, eigenvectors = np.linalg.eigh(
    centered.T @ centered / len(mica_loop)
)
normal = eigenvectors[:, 0]

if np.dot(normal, center - mica_vertices.mean(axis=0)) < 0:
    normal = -normal

offset = -0.030
plane_origin = center + normal * offset

segments = mesh_plane(
    mesh=mhr,
    plane_normal=normal,
    plane_origin=plane_origin
)

path = trimesh.load_path(segments)
contours = []

for curve in path.discrete:
    curve = np.asarray(curve)
    if len(curve) >= 4 and np.linalg.norm(curve[0] - curve[-1]) < 1e-5:
        contours.append(curve[:-1])

if not contours:
    raise RuntimeError("No closed MHR contours found at -30 mm offset.")

# Select the closed contour with the closest perimeter.
candidate = min(
    contours,
    key=lambda p: abs(perimeter(p) - perimeter(mica_loop))
)

# Symmetric nearest-point comparison.
tree_mhr = cKDTree(candidate)
tree_mica = cKDTree(mica_loop)

dist_mica_to_mhr, nearest_mhr = tree_mhr.query(mica_loop)
dist_mhr_to_mica, nearest_mica = tree_mica.query(candidate)

all_distances = np.concatenate([
    dist_mica_to_mhr,
    dist_mhr_to_mica
])

p_mica = perimeter(mica_loop)
p_mhr = perimeter(candidate)

report = {
    "offset_m": offset,
    "plane_normal": normal.tolist(),
    "MICA_vertices": int(len(mica_loop)),
    "MHR_vertices": int(len(candidate)),
    "MICA_perimeter_mm": p_mica * 1000,
    "MHR_perimeter_mm": p_mhr * 1000,
    "perimeter_difference_mm": (p_mhr - p_mica) * 1000,
    "perimeter_difference_percent": (p_mhr / p_mica - 1) * 100,
    "MICA_to_MHR_mean_mm": float(dist_mica_to_mhr.mean() * 1000),
    "MHR_to_MICA_mean_mm": float(dist_mhr_to_mica.mean() * 1000),
    "symmetric_mean_mm": float(all_distances.mean() * 1000),
    "symmetric_median_mm": float(np.median(all_distances) * 1000),
    "symmetric_p95_mm": float(np.percentile(all_distances, 95) * 1000),
    "symmetric_max_mm": float(all_distances.max() * 1000),
    "MICA_centroid": mica_loop.mean(axis=0).tolist(),
    "MHR_centroid": candidate.mean(axis=0).tolist(),
    "centroid_distance_mm": float(
        np.linalg.norm(mica_loop.mean(axis=0) - candidate.mean(axis=0)) * 1000
    )
}

report_path = OUT / "neck_candidate_symmetric_report.json"
report_path.write_text(json.dumps(report, indent=2))

# Build a focused diagnostic scene.
scene = trimesh.Scene()

body = mhr.copy()
body.visual.face_colors = [160, 160, 170, 65]
scene.add_geometry(body, node_name="Original_MHR_translucent")

head = mica.copy()
head.visual.face_colors = [215, 215, 225, 220]
scene.add_geometry(head, node_name="Aligned_MICA")

def add_loop(name, points, color):
    curve = trimesh.load_path(
        np.stack([points, np.roll(points, -1, axis=0)], axis=1)
    )
    curve.colors = np.tile(
        color, (len(curve.entities), 1)
    )
    scene.add_geometry(curve, node_name=name)

add_loop("MICA_boundary_GREEN", mica_loop, [30, 230, 90, 255])
add_loop("MHR_candidate_RED", candidate, [255, 50, 50, 255])

# Show 30 nearest-point correspondence segments.
connectors = []
for i in range(len(mica_loop)):
    j = nearest_mhr[i]
    if i % 1 == 0:
        connectors.append([mica_loop[i], candidate[j]])

if connectors:
    connector_path = trimesh.load_path(np.asarray(connectors))
    connector_path.colors = np.tile(
        [255, 200, 20, 255],
        (len(connector_path.entities), 1)
    )
    scene.add_geometry(
        connector_path,
        node_name="Nearest_Point_Connectors_YELLOW"
    )

glb_path = OUT / "neck_candidate_comparison.glb"
scene.export(glb_path)

print("\n--- SYMMETRIC NECK COMPARISON ---")
for key, value in report.items():
    if isinstance(value, float):
        print(f"{key}: {value:.3f}")
    elif not isinstance(value, list):
        print(f"{key}: {value}")

print("\nGLB:", glb_path)
print("Report:", report_path)

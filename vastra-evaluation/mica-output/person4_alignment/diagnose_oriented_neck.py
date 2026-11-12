import json
import numpy as np
import trimesh
from pathlib import Path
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

# Reconstruct the ordered MICA lower boundary.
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
    raise RuntimeError("MICA boundary is not one closed loop.")

start = min(allowed)
ordered = [start]
previous = None
current = start

while True:
    nxt = next(v for v in adj[current] if v != previous)
    if nxt == start:
        break
    if nxt in ordered:
        raise RuntimeError("Boundary traversal repeated a vertex.")
    ordered.append(nxt)
    previous, current = current, nxt

if len(ordered) != len(allowed):
    raise RuntimeError("Not all MICA boundary vertices were ordered.")

loop = mica_vertices[np.asarray(ordered)]
center = loop.mean(axis=0)

# PCA: smallest eigenvector is the best-fit plane normal.
centered = loop - center
cov = centered.T @ centered / len(loop)
eigenvalues, eigenvectors = np.linalg.eigh(cov)
normal = eigenvectors[:, 0]

# Orient normal from the MICA head toward its lower boundary.
head_center = mica_vertices.mean(axis=0)
if np.dot(normal, center - head_center) < 0:
    normal = -normal

def perimeter(points):
    return float(np.linalg.norm(
        np.roll(points, -1, axis=0) - points,
        axis=1
    ).sum())

def get_contours(segments):
    if segments is None or len(segments) == 0:
        return []
    path = trimesh.load_path(segments)
    result = []
    for curve in path.discrete:
        curve = np.asarray(curve)
        if len(curve) >= 4:
            if np.linalg.norm(curve[0] - curve[-1]) < 1e-5:
                result.append(curve[:-1])
    return result

mica_perimeter = perimeter(loop)
scene = trimesh.Scene()

body_display = mhr.copy()
body_display.visual.face_colors = [175, 175, 185, 100]
scene.add_geometry(body_display, node_name="Original_MHR")

mica_display = mica.copy()
mica_display.visual.face_colors = [215, 215, 225, 255]
scene.add_geometry(mica_display, node_name="Aligned_MICA")

mica_path = trimesh.load_path(
    np.stack([loop, np.roll(loop, -1, axis=0)], axis=1)
)
mica_path.colors = np.tile(
    [30, 220, 90, 255], (len(mica_path.entities), 1)
)
scene.add_geometry(mica_path, node_name="MICA_Lower_Boundary")

# Search 12 cm in either direction, in 1 cm increments.
offsets = np.arange(-0.12, 0.121, 0.01)
records = []

for index, offset in enumerate(offsets):
    plane_origin = center + normal * offset

    segments = mesh_plane(
        mesh=mhr,
        plane_normal=normal,
        plane_origin=plane_origin
    )

    for contour_index, points in enumerate(get_contours(segments)):
        distances = np.linalg.norm(
            points[:, None, :] - loop[None, :, :],
            axis=2
        ).min(axis=1)

        record = {
            "offset_m": float(offset),
            "contour": int(contour_index),
            "vertices": int(len(points)),
            "perimeter_mm": perimeter(points) * 1000,
            "mean_distance_mm": float(distances.mean() * 1000),
            "median_distance_mm": float(np.median(distances) * 1000),
            "p95_distance_mm": float(np.percentile(distances, 95) * 1000),
            "bounds_min": points.min(axis=0).tolist(),
            "bounds_max": points.max(axis=0).tolist()
        }
        records.append(record)

        # Color changes with offset to distinguish nearby planes.
        t = index / max(1, len(offsets) - 1)
        color = [
            int(60 + 170 * t),
            int(180 - 100 * t),
            255,
            255
        ]

        path = trimesh.load_path(
            np.stack([points, np.roll(points, -1, axis=0)], axis=1)
        )
        path.colors = np.tile(
            color, (len(path.entities), 1)
        )
        scene.add_geometry(
            path,
            node_name=f"offset_{offset:+.2f}_contour_{contour_index}"
        )

report = {
    "MICA_boundary_vertices": len(loop),
    "MICA_boundary_perimeter_mm": mica_perimeter * 1000,
    "MICA_boundary_center": center.tolist(),
    "MICA_head_center": head_center.tolist(),
    "PCA_eigenvalues": eigenvalues.tolist(),
    "oriented_plane_normal": normal.tolist(),
    "offset_range_m": [float(offsets.min()), float(offsets.max())],
    "contours": records
}

report_path = OUT / "oriented_neck_report.json"
report_path.write_text(json.dumps(report, indent=2))

glb_path = OUT / "oriented_neck_diagnostic.glb"
scene.export(glb_path)

print("\nMICA boundary perimeter:", round(mica_perimeter * 1000, 2), "mm")
print("MICA boundary center:", center)
print("MICA boundary plane normal:", normal)
print("PCA eigenvalues:", eigenvalues)
print("MHR contours found:", len(records))

print("\nClosest contour candidates:")
for item in sorted(
    records,
    key=lambda x: x["mean_distance_mm"]
)[:15]:
    print(
        f"Offset={item['offset_m']:+.3f} m | "
        f"vertices={item['vertices']:4d} | "
        f"perimeter={item['perimeter_mm']:7.1f} mm | "
        f"mean distance={item['mean_distance_mm']:6.2f} mm | "
        f"p95={item['p95_distance_mm']:6.2f} mm"
    )

print("\nGLB:", glb_path)
print("Report:", report_path)

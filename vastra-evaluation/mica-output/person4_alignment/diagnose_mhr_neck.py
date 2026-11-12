import json
import numpy as np
import trimesh
from pathlib import Path
from trimesh.intersections import mesh_plane

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"
OUT.mkdir(parents=True, exist_ok=True)

# Original, unmodified MHR geometry
data = np.load(ROOT / "vastra-evaluation/vastra.npz")
vertices = data["original_vertices"]
faces = data["faces"]

mhr = trimesh.Trimesh(
    vertices=vertices,
    faces=faces,
    process=False
)

# Fresh aligned MICA head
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

# MICA's larger natural boundary candidate
mica_ids = np.load(OUT / "fresh_mica_boundary_component_1.npy")

def order_boundary_loop(faces, vertex_ids):
    allowed = set(map(int, vertex_ids))

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    edges = np.sort(edges, axis=1)

    unique_edges, counts = np.unique(
        edges, axis=0, return_counts=True
    )

    boundary_edges = unique_edges[counts == 1]
    boundary_edges = [
        (int(a), int(b))
        for a, b in boundary_edges
        if int(a) in allowed and int(b) in allowed
    ]

    adjacency = {}
    for a, b in boundary_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    bad = [v for v in allowed if len(adjacency.get(v, [])) != 2]
    if bad:
        raise RuntimeError(
            f"Boundary is not one closed loop; invalid degree vertices: {bad[:10]}"
        )

    start = min(allowed)
    ordered = [start]
    previous = None
    current = start

    while True:
        neighbors = adjacency[current]
        nxt = neighbors[0] if neighbors[0] != previous else neighbors[1]

        if nxt == start:
            break

        if nxt in ordered:
            raise RuntimeError("Unexpected repeated vertex in boundary traversal")

        ordered.append(nxt)
        previous, current = current, nxt

        if len(ordered) > len(allowed):
            raise RuntimeError("Boundary traversal exceeded vertex count")

    if len(ordered) != len(allowed):
        raise RuntimeError(
            f"Ordered {len(ordered)} of {len(allowed)} boundary vertices"
        )

    return np.asarray(ordered, dtype=np.int64)

mica_ids = order_boundary_loop(mica_faces, mica_ids)
mica_loop = mica_vertices[mica_ids]

print("Ordered MICA boundary vertices:", len(mica_loop))

def perimeter(points):
    if len(points) < 3:
        return 0.0
    return float(np.linalg.norm(
        np.roll(points, -1, axis=0) - points,
        axis=1
    ).sum())

def closed_contours(segments):
    if segments is None or len(segments) == 0:
        return []

    path = trimesh.load_path(segments)
    result = []

    for curve in path.discrete:
        curve = np.asarray(curve)
        if len(curve) >= 4:
            result.append(curve)

    return result

scene = trimesh.Scene()

# Add the original MHR surface in a neutral display color.
body_display = mhr.copy()
body_display.visual.face_colors = [175, 175, 185, 100]
scene.add_geometry(body_display, node_name="Original_MHR")

# Add MICA head for anatomical reference.
mica_display = mica.copy()
mica_display.visual.face_colors = [215, 215, 225, 255]
scene.add_geometry(mica_display, node_name="Aligned_MICA")

# Mark MICA lower boundary.
mica_path = trimesh.load_path(
    np.stack([mica_loop, np.roll(mica_loop, -1, axis=0)], axis=1)
)
mica_path.colors = np.tile([30, 220, 90, 255], (len(mica_path.entities), 1))
scene.add_geometry(mica_path, node_name="MICA_Lower_Boundary")

# Slice original MHR at multiple levels along its native Y axis.
levels = np.round(np.arange(-1.65, -1.249, 0.02), 4)
records = []

for idx, y in enumerate(levels):
    segments = mesh_plane(
        mesh=mhr,
        plane_normal=[0, 1, 0],
        plane_origin=[0, y, 0]
    )

    contours = closed_contours(segments)

    for ci, contour in enumerate(contours):
        # Exclude repeated closing point for metrics.
        points = contour[:-1] if np.allclose(contour[0], contour[-1]) else contour

        if len(points) < 4:
            continue

        distances = np.linalg.norm(
            points[:, None, :] - mica_loop[None, :, :],
            axis=2
        ).min(axis=1)

        record = {
            "y": float(y),
            "contour": int(ci),
            "vertices": int(len(points)),
            "perimeter_mm": perimeter(points) * 1000,
            "mean_distance_to_mica_mm": float(distances.mean() * 1000),
            "median_distance_to_mica_mm": float(np.median(distances) * 1000),
            "p95_distance_to_mica_mm": float(np.percentile(distances, 95) * 1000),
            "bounds_min": points.min(axis=0).tolist(),
            "bounds_max": points.max(axis=0).tolist()
        }
        records.append(record)

        # Color contours by slice level, not by inferred suitability.
        color = [
            int(60 + 170 * idx / max(1, len(levels) - 1)),
            int(180 - 100 * idx / max(1, len(levels) - 1)),
            255,
            255
        ]

        path = trimesh.load_path(
            np.stack([points, np.roll(points, -1, axis=0)], axis=1)
        )
        path.colors = np.tile(color, (len(path.entities), 1))
        scene.add_geometry(
            path,
            node_name=f"MHR_slice_y_{y:.3f}_contour_{ci}"
        )

report = {
    "MHR_vertex_count": int(len(vertices)),
    "MHR_face_count": int(len(faces)),
    "MICA_boundary_vertex_count": int(len(mica_loop)),
    "MICA_boundary_perimeter_mm": perimeter(mica_loop) * 1000,
    "slice_axis": "native MHR Y axis",
    "slice_levels": levels.tolist(),
    "contours": records
}

report_path = OUT / "mhr_neck_slice_report.json"
report_path.write_text(json.dumps(report, indent=2))

glb_path = OUT / "mhr_neck_slice_diagnostic.glb"
scene.export(glb_path)

print("\nMICA lower-boundary perimeter:",
      round(perimeter(mica_loop) * 1000, 2), "mm")
print("MHR contours found:", len(records))

print("\nClosest contour candidates:")
for item in sorted(
    records,
    key=lambda x: x["mean_distance_to_mica_mm"]
)[:12]:
    print(
        f"Y={item['y']:.3f} | "
        f"vertices={item['vertices']:4d} | "
        f"perimeter={item['perimeter_mm']:7.1f} mm | "
        f"mean distance={item['mean_distance_to_mica_mm']:6.2f} mm | "
        f"p95={item['p95_distance_to_mica_mm']:6.2f} mm"
    )

print("\nGLB:", glb_path)
print("Report:", report_path)

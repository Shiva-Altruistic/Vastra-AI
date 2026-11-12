import csv
import json
from pathlib import Path

import numpy as np
import trimesh
from collections import defaultdict
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
BASE = Path("vastra-evaluation/mica-output")

OUT = (
    ROOT
    / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
    / "CUT_SIMULATION_V1"
    / "BOUNDARY_CORRESPONDENCE_V1"
)
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
SAMPLES_PER_EDGE = 5


def find_unique(filename):
    matches = list(BASE.rglob(filename))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {filename}; found {len(matches)}:\n"
            + "\n".join(map(str, matches))
        )
    return matches[0]


def boundary_edges(faces):
    counts = defaultdict(int)
    for face in faces:
        for a, b in (
            (face[0], face[1]),
            (face[1], face[2]),
            (face[2], face[0]),
        ):
            edge = tuple(sorted((int(a), int(b))))
            counts[edge] += 1
    return [edge for edge, count in counts.items() if count == 1]


def order_single_loop(edges):
    graph = defaultdict(set)
    for a, b in edges:
        graph[a].add(b)
        graph[b].add(a)

    bad = {v: len(n) for v, n in graph.items() if len(n) != 2}
    if bad:
        raise RuntimeError(
            f"Boundary is not a simple loop. Bad vertex degrees: {bad}"
        )

    if not graph:
        raise RuntimeError("No boundary edges found.")

    start = min(graph)
    ordered = [start]
    previous = None
    current = start

    while True:
        options = sorted(graph[current] - ({previous} if previous is not None else set()))
        if not options:
            raise RuntimeError("Boundary traversal terminated unexpectedly.")

        nxt = options[0] if len(options) == 1 else (
            options[0] if options[0] != start else options[1]
        )

        if nxt == start:
            break

        if nxt in ordered:
            raise RuntimeError("Boundary traversal encountered a repeated vertex.")

        ordered.append(nxt)
        previous, current = current, nxt

        if len(ordered) > len(graph):
            raise RuntimeError("Boundary traversal exceeded vertex count.")

    if len(ordered) != len(graph):
        raise RuntimeError(
            f"Loop covers {len(ordered)} of {len(graph)} boundary vertices."
        )

    return np.asarray(ordered, dtype=np.int64)


def perimeter(points):
    return float(
        np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum()
    )


def sample_loop(points, subdivisions):
    samples = []
    edge_ids = []
    parameters = []

    for i in range(len(points)):
        a = points[i]
        b = points[(i + 1) % len(points)]

        for j in range(subdivisions):
            t = j / subdivisions
            samples.append(a * (1 - t) + b * t)
            edge_ids.append(i)
            parameters.append(t)

    return (
        np.asarray(samples),
        np.asarray(edge_ids),
        np.asarray(parameters),
    )


def point_to_loop(points, loop):
    """Exact closest point from each query point to every loop segment."""
    a = loop
    b = np.roll(loop, -1, axis=0)
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    denom = np.maximum(denom, 1e-20)

    closest_all = []
    distance_all = []
    edge_all = []
    t_all = []

    for p in points:
        ap = p[None, :] - a
        t = np.einsum("ij,ij->i", ap, ab) / denom
        t = np.clip(t, 0.0, 1.0)
        closest = a + t[:, None] * ab
        d = np.linalg.norm(closest - p[None, :], axis=1)

        k = int(np.argmin(d))
        closest_all.append(closest[k])
        distance_all.append(d[k])
        edge_all.append(k)
        t_all.append(t[k])

    return (
        np.asarray(closest_all),
        np.asarray(distance_all),
        np.asarray(edge_all),
        np.asarray(t_all),
    )


def stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean_mm": float(np.mean(values) * MM),
        "median_mm": float(np.median(values) * MM),
        "p90_mm": float(np.percentile(values, 90) * MM),
        "p95_mm": float(np.percentile(values, 95) * MM),
        "max_mm": float(np.max(values) * MM),
        "min_mm": float(np.min(values) * MM),
    }


def write_boundary_obj(path, mica, cut):
    with path.open("w") as f:
        f.write("# MICA lower-head and MHR cut boundary comparison\n")

        for p in mica:
            f.write(f"v {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")

        for p in cut:
            f.write(f"v {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n")

        f.write("g MICA_lower_boundary\n")
        n = len(mica)
        for i in range(n):
            f.write(f"l {i+1} {((i+1) % n)+1}\n")

        f.write("g MHR_cut_boundary\n")
        offset = n
        m = len(cut)
        for i in range(m):
            f.write(
                f"l {offset+i+1} {offset+((i+1) % m)+1}\n"
            )


def main():
    mica_path = find_unique("mica_head_person4_fresh_aligned.obj")
    boundary_path = find_unique("mica_lower_boundary_ordered_indices.npy")

    region_path = (
        ROOT
        / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
        / "CUT_SIMULATION_V1"
        / "region_00.ply"
    )

    if not region_path.exists():
        raise FileNotFoundError(region_path)

    mica_mesh = trimesh.load(mica_path, force="mesh", process=False)
    mica_vertices = np.asarray(mica_mesh.vertices, dtype=np.float64)
    mica_faces = np.asarray(mica_mesh.faces, dtype=np.int64)

    mica_indices = np.load(boundary_path).astype(np.int64).reshape(-1)

    if len(np.unique(mica_indices)) != len(mica_indices):
        raise ValueError("MICA boundary indices contain duplicates.")

    if mica_indices.min() < 0 or mica_indices.max() >= len(mica_vertices):
        raise ValueError("MICA boundary index outside vertex array.")

    mica_boundary = mica_vertices[mica_indices]

    region_mesh = trimesh.load(region_path, force="mesh", process=False)
    region_vertices = np.asarray(region_mesh.vertices, dtype=np.float64)
    region_faces = np.asarray(region_mesh.faces, dtype=np.int64)

    cut_edges = boundary_edges(region_faces)
    cut_order = order_single_loop(cut_edges)
    cut_boundary = region_vertices[cut_order]

    mica_perimeter = perimeter(mica_boundary)
    cut_perimeter = perimeter(cut_boundary)

    # Sample both loops along their actual line segments.
    mica_samples, mica_sample_edges, mica_sample_t = sample_loop(
        mica_boundary, SAMPLES_PER_EDGE
    )
    cut_samples, cut_sample_edges, cut_sample_t = sample_loop(
        cut_boundary, SAMPLES_PER_EDGE
    )

    # Exact bidirectional point-to-polyline distances.
    mica_closest, mica_dist, mica_nearest_edge, mica_nearest_t = (
        point_to_loop(mica_samples, cut_boundary)
    )
    cut_closest, cut_dist, cut_nearest_edge, cut_nearest_t = (
        point_to_loop(cut_samples, mica_boundary)
    )

    # Vertex-level nearest-boundary correspondence.
    mica_vertex_closest, mica_vertex_dist, mica_vertex_edge, mica_vertex_t = (
        point_to_loop(mica_boundary, cut_boundary)
    )
    cut_vertex_closest, cut_vertex_dist, cut_vertex_edge, cut_vertex_t = (
        point_to_loop(cut_boundary, mica_boundary)
    )

    # Target-to-boundary correspondence for all 30 optimized targets.
    target_file = (
        ROOT / "MICA_MHR_CORRESPONDENCE_OPTIMIZATION_V1"
        / "optimized_30_targets.npy"
    )
    targets = np.load(target_file).astype(np.float64)

    target_closest, target_dist, target_edge, target_t = point_to_loop(
        targets, cut_boundary
    )

    target_to_mica, target_mica_dist, target_mica_edge, target_mica_t = (
        point_to_loop(targets, mica_boundary)
    )

    report = {
        "stage": "Boundary Correspondence Audit V1",
        "mica_mesh": str(mica_path),
        "mica_boundary_indices": str(boundary_path),
        "mhr_region": str(region_path),
        "mica_boundary_vertex_count": int(len(mica_boundary)),
        "mhr_cut_boundary_vertex_count": int(len(cut_boundary)),
        "mica_boundary_perimeter_mm": mica_perimeter * MM,
        "mhr_cut_boundary_perimeter_mm": cut_perimeter * MM,
        "perimeter_difference_mm": (cut_perimeter - mica_perimeter) * MM,
        "perimeter_difference_percent": (
            (cut_perimeter / mica_perimeter - 1) * 100
        ),
        "mica_to_mhr_cut_sampled_distance": stats(mica_dist),
        "mhr_cut_to_mica_sampled_distance": stats(cut_dist),
        "mica_to_mhr_cut_vertex_distance": stats(mica_vertex_dist),
        "mhr_cut_to_mica_vertex_distance": stats(cut_vertex_dist),
        "optimized_targets_to_mhr_cut_distance": stats(target_dist),
        "optimized_targets_to_mica_boundary_distance": stats(target_mica_dist),
        "sample_count_per_direction": int(len(mica_samples)),
        "anatomical_fit_pass": False,
        "limitations": [
            "This audit measures geometric boundary proximity only.",
            "It does not prove one-to-one anatomical correspondence.",
            "It does not evaluate normals, curvature compatibility, or skin overlap.",
            "No mesh geometry is modified.",
        ],
    }

    (OUT / "boundary_correspondence_v1_report.json").write_text(
        json.dumps(report, indent=2)
    )

    # MICA boundary samples -> cut boundary CSV.
    with (OUT / "mica_to_cut_boundary_correspondence.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mica_boundary_index", "mica_vertex_id",
            "nearest_cut_edge", "nearest_cut_edge_t",
            "distance_mm", "mica_x", "mica_y", "mica_z",
            "closest_cut_x", "closest_cut_y", "closest_cut_z",
        ])
        for i, p in enumerate(mica_boundary):
            q = mica_vertex_closest[i]
            writer.writerow([
                i, int(mica_indices[i]), int(mica_vertex_edge[i]),
                float(mica_vertex_t[i]), float(mica_vertex_dist[i] * MM),
                *p.tolist(), *q.tolist()
            ])

    # Cut boundary -> MICA boundary CSV.
    with (OUT / "cut_to_mica_boundary_correspondence.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "cut_boundary_index", "region_vertex_id",
            "nearest_mica_edge", "nearest_mica_edge_t",
            "distance_mm", "cut_x", "cut_y", "cut_z",
            "closest_mica_x", "closest_mica_y", "closest_mica_z",
        ])
        for i, p in enumerate(cut_boundary):
            q = cut_vertex_closest[i]
            writer.writerow([
                i, int(cut_order[i]), int(cut_vertex_edge[i]),
                float(cut_vertex_t[i]), float(cut_vertex_dist[i] * MM),
                *p.tolist(), *q.tolist()
            ])

    with (OUT / "optimized_targets_boundary_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "target_id", "distance_to_cut_mm", "cut_edge", "cut_edge_t",
            "distance_to_mica_mm", "mica_edge", "mica_edge_t"
        ])
        for i in range(len(targets)):
            writer.writerow([
                i,
                float(target_dist[i] * MM),
                int(target_edge[i]),
                float(target_t[i]),
                float(target_mica_dist[i] * MM),
                int(target_mica_edge[i]),
                float(target_mica_t[i]),
            ])

    write_boundary_obj(
        OUT / "mica_and_mhr_boundaries_overlay.obj",
        mica_boundary,
        cut_boundary,
    )

    print("\n========== BOUNDARY CORRESPONDENCE V1 ==========")
    print("MICA boundary vertices:", len(mica_boundary))
    print("MHR cut boundary vertices:", len(cut_boundary))
    print(f"MICA perimeter: {mica_perimeter*MM:.3f} mm")
    print(f"MHR cut perimeter: {cut_perimeter*MM:.3f} mm")
    print(
        f"Perimeter difference: "
        f"{(cut_perimeter/mica_perimeter-1)*100:.2f}%"
    )

    for name, values in [
        ("MICA -> MHR cut (sampled)", mica_dist),
        ("MHR cut -> MICA (sampled)", cut_dist),
        ("MICA -> MHR cut (vertices)", mica_vertex_dist),
        ("MHR cut -> MICA (vertices)", cut_vertex_dist),
        ("Targets -> MHR cut", target_dist),
        ("Targets -> MICA boundary", target_mica_dist),
    ]:
        s = stats(values)
        print(f"\n{name}")
        print(
            "Mean / Median / P95 / Max (mm): "
            f"{s['mean_mm']:.3f} / "
            f"{s['median_mm']:.3f} / "
            f"{s['p95_mm']:.3f} / "
            f"{s['max_mm']:.3f}"
        )

    print("\nAnatomical fit pass: NOT evaluated")
    print("Output:", OUT)
    print("Report:", OUT / "boundary_correspondence_v1_report.json")
    print("Blender overlay:", OUT / "mica_and_mhr_boundaries_overlay.obj")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

from pathlib import Path
import json
import csv
import numpy as np
import trimesh

# ============================================================
# VASTRA AI — TRANSITION GEOMETRY V2
# Subdivided MICA-to-MHR transition surface
#
# Non-destructive:
# - Does not modify MICA source
# - Does not modify MHR source
# - Does not modify the 127-joint skeleton
#
# IMPORTANT:
# Source coordinates are assumed to be metres.
# All reported distances are converted to millimetres.
# ============================================================

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

MICA_OBJ = ROOT / "mica_head_person4_fresh_aligned.obj"

MICA_BOUNDARY = (
    ROOT / "BOUNDARY_RECOVERY_V1"
    / "mica_lower_boundary_ordered_indices.npy"
)

CUT_DIR = (
    ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
    / "CUT_SIMULATION_V1"
)

MHR_REGION = CUT_DIR / "region_00.ply"

OUT = CUT_DIR / "TRANSITION_GEOMETRY_V2"

SAMPLE_COUNT = 240
BRIDGE_INTERVALS = 12

# Coordinate conversion: metres to millimetres.
UNIT_SCALE = 1000.0


# ------------------------------------------------------------
# Mesh loading
# ------------------------------------------------------------

def load_mesh(path):

    mesh = trimesh.load(
        path,
        force="mesh",
        process=False
    )

    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")

    return mesh


# ------------------------------------------------------------
# Boundary extraction
# ------------------------------------------------------------

def extract_boundary_loop(mesh):

    faces = mesh.faces

    edges = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])

    edges = np.sort(edges, axis=1)

    unique_edges, counts = np.unique(
        edges,
        axis=0,
        return_counts=True
    )

    boundary_edges = unique_edges[counts == 1]

    if len(boundary_edges) == 0:
        raise RuntimeError("No boundary edges found.")

    adjacency = {}

    for a, b in boundary_edges:

        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    invalid = {
        v: len(n)
        for v, n in adjacency.items()
        if len(n) != 2
    }

    if invalid:
        raise RuntimeError(
            f"Boundary is not a simple loop: {len(invalid)} invalid vertices."
        )

    start = min(adjacency)

    loop = [start]
    previous = None
    current = start

    while True:

        neighbours = adjacency[current]

        nxt = (
            neighbours[0]
            if neighbours[0] != previous
            else neighbours[1]
        )

        if nxt == start:
            break

        if nxt in loop:
            raise RuntimeError("Repeated boundary vertex.")

        loop.append(nxt)

        previous = current
        current = nxt

        if len(loop) > len(adjacency):
            raise RuntimeError("Boundary traversal exceeded limit.")

    if len(loop) != len(adjacency):
        raise RuntimeError(
            "Boundary graph contains multiple loops or disconnected vertices."
        )

    return np.asarray(loop, dtype=np.int64)


def clean_loop(points):

    points = np.asarray(points, dtype=float)

    keep = [0]

    for i in range(1, len(points)):

        if np.linalg.norm(
            points[i] - points[keep[-1]]
        ) > 1e-9:

            keep.append(i)

    points = points[keep]

    if np.linalg.norm(points[0] - points[-1]) < 1e-9:
        points = points[:-1]

    if len(points) < 3:
        raise RuntimeError("Invalid boundary loop.")

    return points


# ------------------------------------------------------------
# Arc-length resampling
# ------------------------------------------------------------

def resample_loop(points, count):

    points = clean_loop(points)

    closed = np.vstack([
        points,
        points[0]
    ])

    lengths = np.linalg.norm(
        np.diff(closed, axis=0),
        axis=1
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(lengths)
    ])

    total = cumulative[-1]

    if total <= 1e-10:
        raise RuntimeError("Boundary has zero perimeter.")

    targets = np.linspace(
        0,
        total,
        count,
        endpoint=False
    )

    result = np.zeros((count, 3))

    for i, distance in enumerate(targets):

        segment = np.searchsorted(
            cumulative,
            distance,
            side="right"
        ) - 1

        segment = min(segment, len(lengths) - 1)

        t = (
            distance - cumulative[segment]
        ) / max(lengths[segment], 1e-12)

        result[i] = (
            closed[segment] * (1 - t)
            + closed[segment + 1] * t
        )

    return result


def perimeter(points):

    return float(
        np.linalg.norm(
            np.roll(points, -1, axis=0) - points,
            axis=1
        ).sum()
    )


# ------------------------------------------------------------
# Best cyclic correspondence
# ------------------------------------------------------------

def align_loops(a, b):

    best = None

    for reverse in (False, True):

        candidate = b[::-1].copy() if reverse else b.copy()

        for shift in range(len(candidate)):

            shifted = np.roll(
                candidate,
                shift,
                axis=0
            )

            distances = np.linalg.norm(
                a - shifted,
                axis=1
            )

            score = float(np.mean(distances ** 2))

            if best is None or score < best["score"]:

                best = {
                    "score": score,
                    "reverse": reverse,
                    "shift": shift,
                    "points": shifted.copy(),
                    "distances": distances.copy()
                }

    return best


# ------------------------------------------------------------
# Triangle quality
# ------------------------------------------------------------

def triangle_quality(vertices, faces):

    tri = vertices[faces]

    a = np.linalg.norm(
        tri[:, 1] - tri[:, 0],
        axis=1
    )

    b = np.linalg.norm(
        tri[:, 2] - tri[:, 1],
        axis=1
    )

    c = np.linalg.norm(
        tri[:, 0] - tri[:, 2],
        axis=1
    )

    cross = np.cross(
        tri[:, 1] - tri[:, 0],
        tri[:, 2] - tri[:, 0]
    )

    area = 0.5 * np.linalg.norm(cross, axis=1)

    denominator = a*a + b*b + c*c

    quality = np.divide(
        4.0 * np.sqrt(3.0) * area,
        denominator,
        out=np.zeros_like(area),
        where=denominator > 1e-12
    )

    return area, quality


# ------------------------------------------------------------
# Build subdivided transition rings
# ------------------------------------------------------------

def build_bridge(mica_ring, mhr_ring, intervals):

    count = len(mica_ring)

    rings = []

    for k in range(intervals + 1):

        t = k / intervals

        ring = (
            (1.0 - t) * mica_ring
            + t * mhr_ring
        )

        rings.append(ring)

    vertices = np.vstack(rings)

    faces = []

    for k in range(intervals):

        lower = k * count
        upper = (k + 1) * count

        for i in range(count):

            j = (i + 1) % count

            a = lower + i
            b = lower + j
            c = upper + j
            d = upper + i

            faces.append([a, b, c])
            faces.append([a, c, d])

    return vertices, np.asarray(faces, dtype=np.int64), rings


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("\nVASTRA AI — TRANSITION GEOMETRY V2")
    print("=" * 60)

    for path in [
        MICA_OBJ,
        MICA_BOUNDARY,
        MHR_REGION
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    OUT.mkdir(parents=True, exist_ok=True)

    mica_mesh = load_mesh(MICA_OBJ)
    mhr_mesh = load_mesh(MHR_REGION)

    mica_indices = np.asarray(
        np.load(MICA_BOUNDARY),
        dtype=np.int64
    ).reshape(-1)

    if (
        mica_indices.min() < 0
        or mica_indices.max() >= len(mica_mesh.vertices)
    ):
        raise RuntimeError("MICA boundary indices are invalid.")

    mica_loop = clean_loop(
        mica_mesh.vertices[mica_indices]
    )

    mhr_indices = extract_boundary_loop(mhr_mesh)

    mhr_loop = clean_loop(
        mhr_mesh.vertices[mhr_indices]
    )

    mica_perimeter = perimeter(mica_loop)
    mhr_perimeter = perimeter(mhr_loop)

    mica_samples = resample_loop(
        mica_loop,
        SAMPLE_COUNT
    )

    mhr_samples = resample_loop(
        mhr_loop,
        SAMPLE_COUNT
    )

    alignment = align_loops(
        mica_samples,
        mhr_samples
    )

    aligned_mhr = alignment["points"]
    gaps = alignment["distances"]

    print("\nBOUNDARY MEASUREMENTS")

    print(
        f"MICA perimeter: "
        f"{mica_perimeter * UNIT_SCALE:.3f} mm"
    )

    print(
        f"MHR perimeter: "
        f"{mhr_perimeter * UNIT_SCALE:.3f} mm"
    )

    print(
        f"Mean gap: "
        f"{np.mean(gaps) * UNIT_SCALE:.3f} mm"
    )

    print(
        f"P95 gap: "
        f"{np.percentile(gaps, 95) * UNIT_SCALE:.3f} mm"
    )

    print(
        f"Maximum gap: "
        f"{np.max(gaps) * UNIT_SCALE:.3f} mm"
    )

    print("\nBUILDING SUBDIVIDED BRIDGE")

    vertices, faces, rings = build_bridge(
        mica_samples,
        aligned_mhr,
        BRIDGE_INTERVALS
    )

    area, quality = triangle_quality(
        vertices,
        faces
    )

    bridge = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    bridge.export(
        OUT / "transition_bridge_v2.obj"
    )

    # Save a GLB preview too.
    bridge.export(
        OUT / "transition_bridge_v2.glb"
    )

    # Export ring positions for debugging.
    ring_rows = []

    for k, ring in enumerate(rings):

        t = k / BRIDGE_INTERVALS

        for i, point in enumerate(ring):

            ring_rows.append([
                k,
                t,
                i,
                point[0] * UNIT_SCALE,
                point[1] * UNIT_SCALE,
                point[2] * UNIT_SCALE
            ])

    with (
        OUT / "transition_ring_coordinates_mm.csv"
    ).open("w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "ring_index",
            "interpolation",
            "sample_index",
            "x_mm",
            "y_mm",
            "z_mm"
        ])

        writer.writerows(ring_rows)

    # Gap correspondence.
    with (
        OUT / "boundary_gaps_mm.csv"
    ).open("w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "sample_index",
            "gap_mm"
        ])

        for i, gap in enumerate(gaps):

            writer.writerow([
                i,
                gap * UNIT_SCALE
            ])

    # Ring spacing diagnostics.
    ring_spacing = []

    for k in range(BRIDGE_INTERVALS):

        distances = np.linalg.norm(
            rings[k + 1] - rings[k],
            axis=1
        )

        ring_spacing.extend(distances.tolist())

    ring_spacing = np.asarray(ring_spacing)

    # Mesh topology diagnostics.
    edge_faces = bridge.edges_unique_inverse
    edge_counts = np.bincount(
        edge_faces,
        minlength=len(bridge.edges_unique)
    )

    boundary_edge_count = int(np.sum(edge_counts == 1))
    nonmanifold_edge_count = int(np.sum(edge_counts > 2))

    report = {

        "version": "TRANSITION_GEOMETRY_V2",

        "units": {
            "source_coordinate_unit": "metre",
            "reported_measurement_unit": "millimetre",
            "conversion_factor": UNIT_SCALE
        },

        "input": {
            "mica_boundary_vertices": int(len(mica_loop)),
            "mhr_boundary_vertices": int(len(mhr_loop)),
            "mica_perimeter_mm": float(
                mica_perimeter * UNIT_SCALE
            ),
            "mhr_perimeter_mm": float(
                mhr_perimeter * UNIT_SCALE
            )
        },

        "correspondence": {
            "sample_count": SAMPLE_COUNT,
            "mhr_reversed": bool(alignment["reverse"]),
            "cyclic_shift": int(alignment["shift"]),
            "mean_gap_mm": float(
                np.mean(gaps) * UNIT_SCALE
            ),
            "median_gap_mm": float(
                np.median(gaps) * UNIT_SCALE
            ),
            "p95_gap_mm": float(
                np.percentile(gaps, 95) * UNIT_SCALE
            ),
            "maximum_gap_mm": float(
                np.max(gaps) * UNIT_SCALE
            ),
            "minimum_gap_mm": float(
                np.min(gaps) * UNIT_SCALE
            )
        },

        "bridge": {
            "intervals": BRIDGE_INTERVALS,
            "ring_count": len(rings),
            "vertex_count": int(len(vertices)),
            "face_count": int(len(faces)),
            "minimum_triangle_area_mm2": float(
                np.min(area) * UNIT_SCALE**2
            ),
            "minimum_triangle_quality": float(
                np.min(quality)
            ),
            "p05_triangle_quality": float(
                np.percentile(quality, 5)
            ),
            "median_triangle_quality": float(
                np.median(quality)
            ),
            "degenerate_triangle_count": int(
                np.sum(
                    (area < 1e-12)
                    | (quality < 1e-5)
                )
            ),
            "ring_step_mm": {
                "mean": float(
                    np.mean(ring_spacing) * UNIT_SCALE
                ),
                "p95": float(
                    np.percentile(ring_spacing, 95) * UNIT_SCALE
                ),
                "maximum": float(
                    np.max(ring_spacing) * UNIT_SCALE
                )
            },
            "boundary_edge_count": boundary_edge_count,
            "nonmanifold_edge_count": nonmanifold_edge_count
        },

        "limitations": {
            "anatomical_fit_validated": False,
            "self_intersection_validated": False,
            "source_meshes_modified": False,
            "skeleton_modified": False,
            "welding_approved": False,
            "note": (
                "This is a linearly interpolated transition preview. "
                "It does not establish anatomical correspondence, "
                "tangent continuity, self-intersection freedom, "
                "or production readiness."
            )
        }
    }

    report_path = (
        OUT / "transition_geometry_v2_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("TRANSITION GEOMETRY V2 RESULTS")
    print("=" * 60)

    print(
        f"Bridge vertices: {len(vertices)}"
    )

    print(
        f"Bridge faces: {len(faces)}"
    )

    print(
        f"Bridge rings: {len(rings)}"
    )

    print(
        f"Minimum triangle quality: "
        f"{np.min(quality):.6f}"
    )

    print(
        f"5th percentile triangle quality: "
        f"{np.percentile(quality, 5):.6f}"
    )

    print(
        f"Degenerate triangles: "
        f"{report['bridge']['degenerate_triangle_count']}"
    )

    print(
        f"Boundary edges: {boundary_edge_count}"
    )

    print(
        f"Nonmanifold edges: {nonmanifold_edge_count}"
    )

    print("\nSOURCE GEOMETRY UNCHANGED.")
    print("SKELETON UNCHANGED.")
    print("\nReport:", report_path)
    print("OBJ:", OUT / "transition_bridge_v2.obj")
    print("GLB:", OUT / "transition_bridge_v2.glb")


if __name__ == "__main__":
    main()


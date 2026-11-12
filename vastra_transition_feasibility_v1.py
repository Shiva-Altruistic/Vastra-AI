#!/usr/bin/env python3

from pathlib import Path
import json
import csv
import numpy as np
import trimesh

# ============================================================
# VASTRA AI — TRANSITION FEASIBILITY V1
# Non-destructive MICA / MHR boundary analysis
# ============================================================

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

MICA_OBJ = ROOT / "mica-output" / "mica_head_person4_fresh_aligned.obj"
# Correct the path below if your aligned MICA OBJ is in person4_alignment:
if not MICA_OBJ.exists():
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

OUT = CUT_DIR / "TRANSITION_FEASIBILITY_V1"

SAMPLE_COUNT = 240


# ------------------------------------------------------------
# Load mesh
# ------------------------------------------------------------

def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)

    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Could not load mesh: {path}")

    return mesh


# ------------------------------------------------------------
# Extract one ordered boundary loop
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
        edges, axis=0, return_counts=True
    )

    boundary_edges = unique_edges[counts == 1]

    if len(boundary_edges) == 0:
        raise RuntimeError("No boundary edges found.")

    adjacency = {}

    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    bad = {
        vertex: len(neighbours)
        for vertex, neighbours in adjacency.items()
        if len(neighbours) != 2
    }

    if bad:
        raise RuntimeError(
            f"Boundary is not a simple loop. "
            f"{len(bad)} vertices have invalid degree."
        )

    start = min(adjacency)

    loop = [start]
    previous = None
    current = start

    while True:

        neighbours = adjacency[current]

        if neighbours[0] != previous:
            nxt = neighbours[0]
        else:
            nxt = neighbours[1]

        if nxt == start:
            break

        if nxt in loop:
            raise RuntimeError("Repeated vertex during boundary traversal.")

        loop.append(nxt)

        previous = current
        current = nxt

        if len(loop) > len(adjacency):
            raise RuntimeError("Boundary traversal failed.")

    if len(loop) != len(adjacency):
        raise RuntimeError(
            "Boundary contains multiple loops or disconnected sections."
        )

    return np.asarray(loop, dtype=np.int64)


# ------------------------------------------------------------
# Remove consecutive duplicate points
# ------------------------------------------------------------

def clean_loop(points):

    points = np.asarray(points, dtype=float)

    if len(points) < 3:
        raise RuntimeError("Boundary has fewer than 3 points.")

    keep = [0]

    for i in range(1, len(points)):

        distance = np.linalg.norm(
            points[i] - points[keep[-1]]
        )

        if distance > 1e-9:
            keep.append(i)

    points = points[keep]

    if np.linalg.norm(points[0] - points[-1]) < 1e-9:
        points = points[:-1]

    if len(points) < 3:
        raise RuntimeError("Boundary collapsed after cleaning.")

    return points


# ------------------------------------------------------------
# Calculate perimeter
# ------------------------------------------------------------

def calculate_perimeter(points):

    next_points = np.roll(points, -1, axis=0)

    return float(
        np.linalg.norm(next_points - points, axis=1).sum()
    )


# ------------------------------------------------------------
# Resample closed loop using arc length
# ------------------------------------------------------------

def resample_loop(points, count):

    points = clean_loop(points)

    closed = np.vstack([
        points,
        points[0]
    ])

    segment_lengths = np.linalg.norm(
        np.diff(closed, axis=0),
        axis=1
    )

    cumulative = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    total_length = cumulative[-1]

    if total_length <= 1e-8:
        raise RuntimeError("Boundary perimeter is zero.")

    samples = np.linspace(
        0,
        total_length,
        count,
        endpoint=False
    )

    output = np.zeros((count, 3), dtype=float)

    for i, distance in enumerate(samples):

        segment = np.searchsorted(
            cumulative,
            distance,
            side="right"
        ) - 1

        segment = min(segment, len(segment_lengths) - 1)

        segment_length = segment_lengths[segment]

        t = (
            distance - cumulative[segment]
        ) / max(segment_length, 1e-12)

        output[i] = (
            closed[segment] * (1.0 - t)
            + closed[segment + 1] * t
        )

    return output


# ------------------------------------------------------------
# Find best cyclic correspondence
# ------------------------------------------------------------

def align_loops(mica, mhr):

    best = None

    for reversed_order in (False, True):

        candidate = (
            mhr[::-1].copy()
            if reversed_order
            else mhr.copy()
        )

        for shift in range(len(candidate)):

            shifted = np.roll(
                candidate,
                shift,
                axis=0
            )

            distances = np.linalg.norm(
                mica - shifted,
                axis=1
            )

            score = float(np.mean(distances ** 2))

            if best is None or score < best["score"]:

                best = {
                    "score": score,
                    "reversed": reversed_order,
                    "shift": shift,
                    "points": shifted.copy(),
                    "distances": distances.copy()
                }

    return best


# ------------------------------------------------------------
# Bridge triangle quality
# ------------------------------------------------------------

def calculate_triangle_quality(vertices, faces):

    triangles = vertices[faces]

    a = np.linalg.norm(
        triangles[:, 1] - triangles[:, 0],
        axis=1
    )

    b = np.linalg.norm(
        triangles[:, 2] - triangles[:, 1],
        axis=1
    )

    c = np.linalg.norm(
        triangles[:, 0] - triangles[:, 2],
        axis=1
    )

    area = 0.5 * np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        ),
        axis=1
    )

    denominator = a*a + b*b + c*c

    quality = np.divide(
        4.0 * np.sqrt(3.0) * area,
        denominator,
        out=np.zeros_like(area),
        where=denominator > 1e-12
    )

    return area, quality


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("\nVASTRA AI — TRANSITION FEASIBILITY V1")
    print("=" * 55)

    for path in [
        MICA_OBJ,
        MICA_BOUNDARY,
        MHR_REGION
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Required input does not exist:\n{path}"
            )

    OUT.mkdir(parents=True, exist_ok=True)

    print("\nLoading MICA mesh...")
    mica_mesh = load_mesh(MICA_OBJ)

    print("Loading MHR cut region...")
    mhr_mesh = load_mesh(MHR_REGION)

    mica_indices = np.asarray(
        np.load(MICA_BOUNDARY),
        dtype=np.int64
    ).reshape(-1)

    if (
        mica_indices.min() < 0
        or mica_indices.max() >= len(mica_mesh.vertices)
    ):
        raise RuntimeError(
            "MICA boundary indices do not match the MICA mesh."
        )

    mica_loop = clean_loop(
        mica_mesh.vertices[mica_indices]
    )

    mhr_indices = extract_boundary_loop(mhr_mesh)

    mhr_loop = clean_loop(
        mhr_mesh.vertices[mhr_indices]
    )

    print(f"MICA boundary vertices: {len(mica_loop)}")
    print(f"MHR boundary vertices: {len(mhr_loop)}")

    mica_perimeter = calculate_perimeter(mica_loop)
    mhr_perimeter = calculate_perimeter(mhr_loop)

    print(f"MICA perimeter: {mica_perimeter:.3f} mm")
    print(f"MHR perimeter: {mhr_perimeter:.3f} mm")

    print("\nResampling boundaries...")

    mica_samples = resample_loop(
        mica_loop,
        SAMPLE_COUNT
    )

    mhr_samples = resample_loop(
        mhr_loop,
        SAMPLE_COUNT
    )

    print("Searching orientation and cyclic alignment...")

    alignment = align_loops(
        mica_samples,
        mhr_samples
    )

    aligned_mhr = alignment["points"]
    distances = alignment["distances"]

    print("\nGenerating separate bridge preview...")

    vertices = np.vstack([
        mica_samples,
        aligned_mhr
    ])

    faces = []

    for i in range(SAMPLE_COUNT):

        j = (i + 1) % SAMPLE_COUNT

        a = i
        b = j
        c = SAMPLE_COUNT + j
        d = SAMPLE_COUNT + i

        faces.append([a, b, c])
        faces.append([a, c, d])

    faces = np.asarray(faces, dtype=np.int64)

    area, quality = calculate_triangle_quality(
        vertices,
        faces
    )

    bridge = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False
    )

    bridge.export(
        OUT / "transition_bridge_preview.obj"
    )

    # Export aligned loops for Blender inspection.
    lines = [
        "# MICA boundary followed by MHR boundary"
    ]

    for point in mica_samples:
        lines.append(
            "v {:.9f} {:.9f} {:.9f}".format(*point)
        )

    for point in aligned_mhr:
        lines.append(
            "v {:.9f} {:.9f} {:.9f}".format(*point)
        )

    for i in range(SAMPLE_COUNT):

        j = (i + 1) % SAMPLE_COUNT

        lines.append(f"l {i+1} {j+1}")

        lines.append(
            f"l {SAMPLE_COUNT+i+1} {SAMPLE_COUNT+j+1}"
        )

    (
        OUT / "aligned_boundary_loops.obj"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    # Save per-sample correspondence.
    csv_path = OUT / "boundary_correspondence.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "sample_index",
            "mica_x", "mica_y", "mica_z",
            "mhr_x", "mhr_y", "mhr_z",
            "gap_mm"
        ])

        for i in range(SAMPLE_COUNT):

            writer.writerow([
                i,
                *mica_samples[i],
                *aligned_mhr[i],
                distances[i]
            ])

    report = {

        "status": "GEOMETRIC_FEASIBILITY_ONLY",

        "mica_source": str(MICA_OBJ),
        "mhr_source": str(MHR_REGION),

        "mica_boundary_vertices": int(len(mica_loop)),
        "mhr_boundary_vertices": int(len(mhr_loop)),

        "sample_count": SAMPLE_COUNT,

        "mica_perimeter_mm": float(mica_perimeter),
        "mhr_perimeter_mm": float(mhr_perimeter),

        "perimeter_ratio": float(
            mhr_perimeter / mica_perimeter
        ),

        "alignment": {
            "mhr_reversed": bool(alignment["reversed"]),
            "cyclic_shift": int(alignment["shift"]),
            "rms_gap_mm": float(
                np.sqrt(alignment["score"])
            )
        },

        "gap_mm": {
            "mean": float(np.mean(distances)),
            "median": float(np.median(distances)),
            "p95": float(np.percentile(distances, 95)),
            "maximum": float(np.max(distances)),
            "minimum": float(np.min(distances)),
            "standard_deviation": float(np.std(distances))
        },

        "bridge_quality": {
            "triangle_count": int(len(faces)),
            "minimum_area_mm2": float(np.min(area)),
            "minimum_normalized_quality": float(
                np.min(quality)
            ),
            "p05_normalized_quality": float(
                np.percentile(quality, 5)
            ),
            "degenerate_triangle_count": int(
                np.sum(
                    (area < 1e-8)
                    | (quality < 1e-4)
                )
            )
        },

        "approval": {
            "anatomical_fit": False,
            "welding_allowed": False,
            "skeleton_modified": False,
            "source_meshes_modified": False
        }
    }

    report_path = (
        OUT / "transition_feasibility_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("TRANSITION FEASIBILITY RESULTS")
    print("=" * 55)

    print(
        f"Best MHR orientation reversed: "
        f"{alignment['reversed']}"
    )

    print(
        f"Best cyclic shift: "
        f"{alignment['shift']}"
    )

    print(
        f"RMS gap: "
        f"{np.sqrt(alignment['score']):.3f} mm"
    )

    print(
        f"Mean gap: "
        f"{np.mean(distances):.3f} mm"
    )

    print(
        f"Median gap: "
        f"{np.median(distances):.3f} mm"
    )

    print(
        f"P95 gap: "
        f"{np.percentile(distances, 95):.3f} mm"
    )

    print(
        f"Maximum gap: "
        f"{np.max(distances):.3f} mm"
    )

    print(
        f"Minimum triangle quality: "
        f"{np.min(quality):.6f}"
    )

    print(
        f"Degenerate triangles: "
        f"{report['bridge_quality']['degenerate_triangle_count']}"
    )

    print("\nSource meshes were NOT modified.")
    print("Skeleton was NOT modified.")

    print(f"\nReport: {report_path}")
    print(
        f"Bridge: "
        f"{OUT / 'transition_bridge_preview.obj'}"
    )

    print("\nFEASIBILITY TEST COMPLETED.")


if __name__ == "__main__":
    main()


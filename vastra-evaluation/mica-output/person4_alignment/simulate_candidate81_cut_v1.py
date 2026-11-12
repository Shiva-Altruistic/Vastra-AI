import json
from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

MESH_FILE = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
CANDIDATE_FILE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION/candidate_81.npy"
AUDIT_FILE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_FEASIBILITY_V1/candidate81_cut_feasibility_report.json"

OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/CUT_SIMULATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1000.0
TARGET_INDICES = [
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
]

def edge_key(a, b):
    return (int(min(a, b)), int(max(a, b)))

def edge_incidence(faces):
    incidence = defaultdict(list)
    for fi, face in enumerate(faces):
        for a, b in ((face[0], face[1]),
                     (face[1], face[2]),
                     (face[2], face[0])):
            incidence[edge_key(a, b)].append(fi)
    return incidence

def mesh_topology(vertices, faces):
    incidence = edge_incidence(faces)
    boundary = [e for e, fs in incidence.items() if len(fs) == 1]
    nonmanifold = [e for e, fs in incidence.items() if len(fs) > 2]

    # Boundary graph: every vertex should have degree two for a
    # collection of simple closed boundary loops.
    graph = defaultdict(set)
    for a, b in boundary:
        graph[a].add(b)
        graph[b].add(a)

    bad_degree = {
        str(v): len(neighbors)
        for v, neighbors in graph.items()
        if len(neighbors) != 2
    }

    loops = 0
    seen = set()
    for start in graph:
        if start in seen:
            continue
        loops += 1
        stack = [start]
        seen.add(start)
        while stack:
            u = stack.pop()
            for v in graph[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)

    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "boundary_edges": int(len(boundary)),
        "nonmanifold_edges": int(len(nonmanifold)),
        "boundary_loop_count": int(loops),
        "boundary_vertices_with_degree_not_2": bad_degree,
    }

def main():
    data = np.load(MESH_FILE)
    vertices = data["refined_vertices"].astype(np.float64)
    original_faces = data["refined_faces"].astype(np.int64)
    points = np.load(CANDIDATE_FILE).astype(np.float64)
    audit = json.loads(AUDIT_FILE.read_text())

    if len(points) != 120 or points.shape[1] != 3:
        raise ValueError("Unexpected contour shape.")

    if len(TARGET_INDICES) != 30:
        raise ValueError("Unexpected target index count.")

    if audit.get("ready_for_cut_simulation") is not True:
        raise RuntimeError("Pre-cut feasibility audit did not pass.")

    target_info = audit["target_faces"]
    segment_rows = audit["segment_classification"]

    # Map contour target indices to newly inserted vertex IDs.
    target_vertex_ids = {}
    target_positions = {}
    target_face_ids = {}

    new_vertices = vertices.tolist()

    for point_index in TARGET_INDICES:
        info = target_info[str(point_index)]
        fid = int(info["face_id"])
        face = original_faces[fid]
        bary = np.asarray(info["barycentric"], dtype=np.float64)

        if not np.isclose(bary.sum(), 1.0, atol=1e-6):
            raise ValueError(f"Invalid barycentric coordinates at {point_index}")

        if np.min(bary) < -1e-7:
            raise ValueError(f"Target {point_index} lies outside its face.")

        position = bary @ vertices[face]
        new_id = len(new_vertices)

        new_vertices.append(position.tolist())
        target_vertex_ids[point_index] = new_id
        target_positions[point_index] = position
        target_face_ids[point_index] = fid

    new_vertices = np.asarray(new_vertices, dtype=np.float64)

    # Recover the two mesh vertices joined to each inserted target point.
    target_neighbors = defaultdict(set)
    contour_edges = set()

    for row in segment_rows:
        if not row.get("valid"):
            raise ValueError(f"Invalid contour segment: {row}")

        if row["type"] == "mesh_edge":
            va, vb = row["mesh_vertices"]
            contour_edges.add(edge_key(va, vb))

        elif row["type"] == "target_face_connector":
            i = int(row["from_point"])
            j = int(row["to_point"])
            target_index = i if i in target_vertex_ids else (
                0 if j == 119 else j
            )

            if target_index not in target_vertex_ids:
                raise ValueError(f"Cannot resolve target for segment {row}")

            mesh_vertex = int(row["mesh_vertex"])
            target_neighbors[target_index].add(mesh_vertex)

            contour_edges.add(
                edge_key(target_vertex_ids[target_index], mesh_vertex)
            )

        else:
            raise ValueError(f"Unknown segment type: {row['type']}")

    # Each target must have exactly two contour-connected mesh vertices.
    for point_index in TARGET_INDICES:
        neighbors = target_neighbors[point_index]
        fid = target_face_ids[point_index]
        face_vertices = set(map(int, original_faces[fid]))

        if len(neighbors) != 2:
            raise ValueError(
                f"Target {point_index} has {len(neighbors)} connector vertices."
            )

        if not neighbors.issubset(face_vertices):
            raise ValueError(
                f"Target {point_index} connector is outside its target face."
            )

    # Subdivide each target triangle into three triangles.
    # The inserted point is shared by all three triangles.
    # This preserves the complete original triangular surface.
    target_face_to_point = {
        target_face_ids[i]: i for i in TARGET_INDICES
    }

    if len(target_face_to_point) != 30:
        raise ValueError("Target faces are not unique.")

    split_faces = []
    replaced_face_ids = set(target_face_to_point)

    for fid, face in enumerate(original_faces):
        if fid not in replaced_face_ids:
            split_faces.append(face.tolist())
            continue

        point_index = target_face_to_point[fid]
        p = target_vertex_ids[point_index]
        a, b, c = map(int, face)

        split_faces.extend([
            [a, b, p],
            [b, c, p],
            [c, a, p],
        ])

    split_faces = np.asarray(split_faces, dtype=np.int64)

    # Verify every intended contour edge exists exactly twice.
    incidence = edge_incidence(split_faces)
    missing_cut_edges = []
    bad_cut_edge_incidence = []

    for edge in contour_edges:
        count = len(incidence.get(edge, []))
        if count == 0:
            missing_cut_edges.append(edge)
        elif count != 2:
            bad_cut_edge_incidence.append((edge, count))

    if missing_cut_edges or bad_cut_edge_incidence:
        raise RuntimeError(
            f"Contour edge construction failed: "
            f"missing={len(missing_cut_edges)}, "
            f"bad_incidence={len(bad_cut_edge_incidence)}"
        )

    # Construct face adjacency, excluding adjacency across cut edges.
    rows = []
    cols = []

    for edge, adjacent_faces in incidence.items():
        if len(adjacent_faces) != 2:
            continue
        if edge in contour_edges:
            continue

        f0, f1 = adjacent_faces
        rows.extend([f0, f1])
        cols.extend([f1, f0])

    adjacency = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)),
        shape=(len(split_faces), len(split_faces))
    ).tocsr()

    component_count, labels = connected_components(
        adjacency,
        directed=False,
        return_labels=True
    )

    component_sizes = np.bincount(labels)

    # Build a separate mesh for each connected surface region.
    component_reports = []
    all_component_meshes = []

    for component_id in range(component_count):
        selected_faces = split_faces[labels == component_id]

        used_vertices = np.unique(selected_faces.reshape(-1))
        remap = np.full(len(new_vertices), -1, dtype=np.int64)
        remap[used_vertices] = np.arange(len(used_vertices))

        local_faces = remap[selected_faces]
        local_vertices = new_vertices[used_vertices]

        mesh = trimesh.Trimesh(
            vertices=local_vertices,
            faces=local_faces,
            process=False
        )

        mesh.export(OUT / f"region_{component_id:02d}.ply")
        mesh.export(OUT / f"region_{component_id:02d}.glb")

        topology = mesh_topology(local_vertices, local_faces)

        component_reports.append({
            "component_id": int(component_id),
            "face_count": int(len(selected_faces)),
            "face_fraction": float(
                len(selected_faces) / len(split_faces)
            ),
            "topology": topology,
        })

        all_component_meshes.append(mesh)

    # Export the complete subdivided surface before vertex duplication.
    split_mesh = trimesh.Trimesh(
        vertices=new_vertices,
        faces=split_faces,
        process=False
    )
    split_mesh.export(OUT / "subdivided_surface_before_separation.ply")

    # Export ordered contour using the validated segment classifications.
    point_to_vertex = {}

    for i, vid in target_vertex_ids.items():
        point_to_vertex[i] = int(vid)

    for row in segment_rows:
        i = int(row["from_point"])
        j = int(row["to_point"])

        if row["type"] == "mesh_edge":
            va, vb = map(int, row["mesh_vertices"])
            point_to_vertex[i] = va
            point_to_vertex[j] = vb

        elif row["type"] == "target_face_connector":
            mesh_vid = int(row["mesh_vertex"])

            if i in target_vertex_ids:
                point_to_vertex[j] = mesh_vid
            elif j in target_vertex_ids or j == 119:
                point_to_vertex[i] = mesh_vid
            else:
                raise RuntimeError(
                    f"Cannot resolve connector segment {i}->{j}"
                )

    # The final contour point is the duplicate closure point 119.
    point_to_vertex[119] = point_to_vertex[0]

    missing = [
        i for i in range(119)
        if i not in point_to_vertex
    ]
    if missing:
        raise RuntimeError(
            f"Unmapped contour points: {missing}"
        )

    with (OUT / "candidate81_cut_contour.obj").open("w") as f:
        f.write("# Candidate 81 ordered cut contour\\n")

        for i in range(119):
            x, y, z = new_vertices[point_to_vertex[i]]
            f.write(f"v {x:.10f} {y:.10f} {z:.10f}\\n")

        for i in range(119):
            f.write(f"l {i+1} {((i+1) % 119)+1}\\n")

    original_topology = mesh_topology(vertices, original_faces)
    split_topology = mesh_topology(new_vertices, split_faces)

    expected_boundary_edges = len(contour_edges)

    region_checks_pass = (
        component_count == 2
        and all(
            r["topology"]["nonmanifold_edges"] == 0
            and r["topology"]["boundary_edges"] == expected_boundary_edges
            and r["topology"]["boundary_loop_count"] == 1
            and not r["topology"]["boundary_vertices_with_degree_not_2"]
            for r in component_reports
        )
    )

    report = {
        "stage": "Non-destructive Candidate 81 Cut Simulation V1",
        "source_candidate": str(CANDIDATE_FILE),
        "source_mesh": str(MESH_FILE),
        "original_mesh_topology": original_topology,
        "target_face_count": len(replaced_face_ids),
        "inserted_target_vertex_count": len(target_vertex_ids),
        "contour_edge_count": len(contour_edges),
        "split_mesh_topology": split_topology,
        "face_component_count_after_contour_separation": int(component_count),
        "component_face_counts": component_sizes.tolist(),
        "regions": component_reports,
        "expected_boundary_edges_per_region": int(expected_boundary_edges),
        "region_topology_pass": bool(region_checks_pass),
        "anatomical_seam_validated": False,
        "mesh_welded": False,
        "original_mesh_modified": False,
        "limitations": [
            "This is a topological cut simulation, not an anatomical validation.",
            "The contour is still a provisional geometric candidate.",
            "No MICA mesh has been joined or welded.",
            "No original mesh geometry was overwritten.",
            "The two regions require visual inspection before any deformation or joining."
        ]
    }

    (OUT / "cut_simulation_v1_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\n========== CUT SIMULATION V1 ==========")
    print("Original vertices:", len(vertices))
    print("Original faces:", len(original_faces))
    print("Inserted target vertices:", len(target_vertex_ids))
    print("Subdivided faces:", len(split_faces))
    print("Contour edges:", len(contour_edges))
    print("Face components:", component_count)

    for r in component_reports:
        print(f"\nREGION {r['component_id']}")
        print("Faces:", r["face_count"])
        print("Boundary edges:", r["topology"]["boundary_edges"])
        print("Non-manifold edges:", r["topology"]["nonmanifold_edges"])
        print("Boundary loops:", r["topology"]["boundary_loop_count"])
        print(
            "Bad boundary vertex degrees:",
            len(r["topology"]["boundary_vertices_with_degree_not_2"])
        )

    print("\nREGION TOPOLOGY PASS:", region_checks_pass)
    print("Output:", OUT)
    print("Report:", OUT / "cut_simulation_v1_report.json")

if __name__ == "__main__":
    main()

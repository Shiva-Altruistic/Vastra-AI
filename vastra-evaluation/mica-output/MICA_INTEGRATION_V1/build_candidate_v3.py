import json
import numpy as np
import trimesh
from pathlib import Path

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

# Load original SAM-3D body data
data = np.load(ROOT / "vastra.npz")
native_vertices = data["original_vertices"].astype(np.float64)
faces = data["faces"].astype(np.int64)

mask = np.load(
    Path("phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy")
).astype(bool)

if len(mask) != len(faces):
    raise RuntimeError("Face mask does not match the SAM-3D topology.")

# Verified native-to-export coordinate transform
R = np.diag([1.0, -1.0, -1.0])
translation = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def transform(points):
    return np.asarray(points) @ R + translation

export_vertices = transform(native_vertices)
saved_vertices = data["vertices"]

transform_error = np.linalg.norm(export_vertices - saved_vertices, axis=1)
if transform_error.max() > 1e-5:
    raise RuntimeError("Coordinate transform verification failed.")

# Load ordered seam correspondence
seam = np.load(OUT / "ordered_seam_correspondence.npz")
boundary_ids = seam["mhr_boundary_vertex_ids"].astype(np.int64)
projected_native = seam["mica_projected_points"].astype(np.float64)
projection_distances = seam["projection_distances"]

if len(boundary_ids) != len(projected_native):
    raise RuntimeError("MHR and MICA seam point counts differ.")

if len(boundary_ids) < 3:
    raise RuntimeError("Insufficient seam points.")

if len(np.unique(boundary_ids)) != len(boundary_ids):
    raise RuntimeError("MHR seam contains duplicate vertex IDs.")

# Verify seam vertices are actually on the removed-region boundary
selected_faces = faces[mask]
remaining_faces = faces[~mask]

edge_counts = {}
for tri in selected_faces:
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        edge = tuple(sorted((int(a), int(b))))
        edge_counts[edge] = edge_counts.get(edge, 0) + 1

selected_boundary_edges = {
    edge for edge, count in edge_counts.items() if count == 1
}
boundary_vertices_from_mask = set(
    vertex for edge in selected_boundary_edges for vertex in edge
)

if set(boundary_ids.tolist()) != boundary_vertices_from_mask:
    raise RuntimeError(
        "Ordered seam IDs do not match the selected MHR region boundary."
    )

# Remaining MHR body
body = trimesh.Trimesh(
    vertices=export_vertices.copy(),
    faces=remaining_faces.copy(),
    process=False
)

# Aligned MICA head in the same export frame
mica = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

mica_vertices = transform(np.asarray(mica.vertices))
mica_faces = np.asarray(mica.faces).copy()

head = trimesh.Trimesh(
    vertices=mica_vertices.copy(),
    faces=mica_faces,
    process=False
)

# Build a transition collar between the MHR boundary and MICA projection.
# This is a preview bridge; the MICA surface is not yet cut along this loop.
body_ring = export_vertices[boundary_ids]
mica_ring = transform(projected_native)

n = len(body_ring)
collar_vertices = np.vstack([body_ring, mica_ring])
collar_faces = []

for i in range(n):
    j = (i + 1) % n
    collar_faces.append([i, j, n + j])
    collar_faces.append([i, n + j, n + i])

collar = trimesh.Trimesh(
    vertices=collar_vertices,
    faces=np.asarray(collar_faces, dtype=np.int64),
    process=False
)

# Export all three components together for visual inspection.
scene = trimesh.Scene()
scene.add_geometry(body, geom_name="MHR_Body_Remaining")
scene.add_geometry(head, geom_name="MICA_Head")
scene.add_geometry(collar, geom_name="MHR_MICA_Transition_Collar")

glb_path = OUT / "vastra_mica_mhr_candidate_v3.glb"
scene.export(glb_path)

# Also export the collar separately for inspection.
collar.export(OUT / "transition_collar_v3.obj")

report = {
    "candidate": "Vastra MICA-MHR V3",
    "status": "VISUAL_TRANSITION_CANDIDATE",
    "coordinate_frame": "SAM-3D exported coordinate frame",
    "coordinate_transform_max_error": float(transform_error.max()),
    "mhr_remaining_faces": int(len(body.faces)),
    "mica_faces": int(len(head.faces)),
    "collar_faces": int(len(collar.faces)),
    "seam_correspondence_points": int(n),
    "projection_distance_mean_mm": float(projection_distances.mean()),
    "projection_distance_max_mm": float(projection_distances.max()),
    "original_assets_modified": False,
    "transition_collar_created": True,
    "mica_surface_cut": False,
    "watertight_manifold_verified": False,
    "skinning_transferred_to_mica": False,
    "next_required_operation": "Cut MICA surface along projected seam, stitch boundary loops, validate manifold topology, then transfer head skinning."
}

(OUT / "candidate_v3_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nV3 GLB:", glb_path)
print("V3 report:", OUT / "candidate_v3_report.json")

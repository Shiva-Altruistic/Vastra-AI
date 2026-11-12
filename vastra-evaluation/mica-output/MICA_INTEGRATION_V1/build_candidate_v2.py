import json
import numpy as np
import trimesh
from pathlib import Path

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"

data = np.load(ROOT / "vastra.npz")

native_vertices = data["original_vertices"].astype(np.float64)
faces = data["faces"].copy()

mask = np.load(
    Path("phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy")
).astype(bool)

# Exact transformation verified against the original exported vertices.
R = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0]
])

translation = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def transform(points):
    return points @ R + translation

# Transform the MHR body into the original export coordinate frame.
export_vertices = transform(native_vertices)

# Verify against SAM-3D's saved exported vertices.
saved_export_vertices = data["vertices"]
verification_error = np.linalg.norm(
    export_vertices - saved_export_vertices, axis=1
)

if verification_error.max() > 1e-5:
    raise RuntimeError("Coordinate transformation verification failed.")

# Preserve MHR geometry outside the facial region.
body = trimesh.Trimesh(
    vertices=export_vertices.copy(),
    faces=faces[~mask].copy(),
    process=False
)

# Transform aligned MICA head using exactly the same transformation.
mica_native = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

mica_export_vertices = transform(np.asarray(mica_native.vertices))

head = trimesh.Trimesh(
    vertices=mica_export_vertices,
    faces=np.asarray(mica_native.faces).copy(),
    process=False
)

scene = trimesh.Scene()
scene.add_geometry(body, geom_name="MHR_Body_Remaining")
scene.add_geometry(head, geom_name="MICA_Head_ExportFrame")

glb_path = OUT / "vastra_mica_mhr_candidate_v2.glb"
scene.export(glb_path)

body.export(OUT / "mhr_body_remaining_v2.obj")
head.export(OUT / "mica_head_candidate_v2.obj")

report = {
    "candidate": "Vastra MICA-MHR V2",
    "coordinate_frame": "SAM-3D exported coordinate frame",
    "coordinate_transform_max_error": float(verification_error.max()),
    "remaining_mhr_faces": int(len(body.faces)),
    "mica_faces": int(len(head.faces)),
    "original_geometry_modified": False,
    "meshes_stitched": False,
    "skinning_transferred": False,
    "status": "TRANSFORMED_GEOMETRY_CANDIDATE"
}

(OUT / "candidate_v2_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nExported:", glb_path)

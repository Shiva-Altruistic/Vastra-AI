import json
import numpy as np
import trimesh
from pathlib import Path

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"
OUT.mkdir(parents=True, exist_ok=True)

# Load original Person 4 MHR geometry.
data = np.load(ROOT / "vastra.npz")
mhr_vertices = data["original_vertices"].copy()
mhr_faces = data["faces"].copy()

# Load the approved full-face candidate triangle mask.
mask_path = Path(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
)
face_mask = np.load(mask_path).astype(bool)

if len(face_mask) != len(mhr_faces):
    raise ValueError("MHR triangle mask does not match source mesh.")

# Retain all MHR triangles outside the facial replacement region.
remaining_faces = mhr_faces[~face_mask]

# Load the aligned MICA head.
mica = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

# Create separate meshes to preserve their identities in the GLB.
mhr_body = trimesh.Trimesh(
    vertices=mhr_vertices,
    faces=remaining_faces,
    process=False
)

mica_head = trimesh.Trimesh(
    vertices=np.asarray(mica.vertices).copy(),
    faces=np.asarray(mica.faces).copy(),
    process=False
)

scene = trimesh.Scene()
scene.add_geometry(mhr_body, geom_name="MHR_Body_Remaining")
scene.add_geometry(mica_head, geom_name="MICA_Aligned_Head")

glb_path = OUT / "vastra_mica_mhr_candidate_v1.glb"
obj_body_path = OUT / "mhr_body_remaining_v1.obj"
obj_mica_path = OUT / "mica_head_candidate_v1.obj"

mhr_body.export(obj_body_path)
mica_head.export(obj_mica_path)
scene.export(glb_path)

report = {
    "candidate": "Vastra MICA-MHR Geometry Candidate V1",
    "source_mhr_vertices": int(len(mhr_vertices)),
    "source_mhr_faces": int(len(mhr_faces)),
    "removed_mhr_faces": int(face_mask.sum()),
    "remaining_mhr_faces": int(len(remaining_faces)),
    "mica_vertices": int(len(mica.vertices)),
    "mica_faces": int(len(mica.faces)),
    "combined_scene_meshes": 2,
    "original_source_modified": False,
    "watertight_stitching": False,
    "skinning_transferred": False,
    "status": "EXPERIMENTAL_GEOMETRY_CANDIDATE"
}

(OUT / "candidate_v1_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nExported:")
print(glb_path)
print(obj_body_path)
print(obj_mica_path)

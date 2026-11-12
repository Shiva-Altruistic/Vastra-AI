import numpy as np
import trimesh
import json
from pathlib import Path

ROOT = Path.cwd()

BODY_PATH = ROOT / "vastra-evaluation/vastra.npz"
MASK_PATH = ROOT / "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"

HEAD_PATH = ROOT / (
    "vastra-evaluation/mica-output/person4_alignment/"
    "mica_head_person4_fresh_aligned_vertices.npy"
)

OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"
OUT.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT / "mica_mhr_head_body_overlay_native.glb"

print("[1/5] Loading native MHR body...")

data = np.load(BODY_PATH)

body_vertices = data["original_vertices"].astype(np.float64)
body_faces = data["faces"].astype(np.int64)

mask = np.load(MASK_PATH).astype(bool)

if len(mask) != len(body_faces):
    raise ValueError("Face mask topology mismatch")

body_remaining_faces = body_faces[~mask]

print("Body vertices:", len(body_vertices))
print("Original body faces:", len(body_faces))
print("Removed facial faces:", int(mask.sum()))
print("Remaining body faces:", len(body_remaining_faces))

print("\n[2/5] Loading freshly aligned MICA head...")

head_vertices = np.load(HEAD_PATH).astype(np.float64)

head_obj = trimesh.load(
    ROOT / "vastra-evaluation/mica-output/vastra_mica_head.obj",
    force="mesh",
    process=False
)

head_faces = np.asarray(head_obj.faces, dtype=np.int64)

if len(head_vertices) != len(head_obj.vertices):
    raise ValueError("MICA vertex count mismatch")

print("MICA vertices:", len(head_vertices))
print("MICA faces:", len(head_faces))

print("\n[3/5] Verifying common coordinate frame...")

body_center = body_vertices.mean(axis=0)
head_center = head_vertices.mean(axis=0)

print("Native body center:", body_center)
print("Aligned head center:", head_center)

print("Body bounds:", body_vertices.min(axis=0),
      body_vertices.max(axis=0))

print("Head bounds:", head_vertices.min(axis=0),
      head_vertices.max(axis=0))

print("\n[4/5] Building diagnostic overlay...")

body_mesh = trimesh.Trimesh(
    vertices=body_vertices,
    faces=body_remaining_faces,
    process=False
)

head_mesh = trimesh.Trimesh(
    vertices=head_vertices,
    faces=head_faces,
    process=False
)

body_mesh.visual.face_colors = [130, 155, 190, 255]
head_mesh.visual.face_colors = [225, 185, 145, 255]

scene = trimesh.Scene()

scene.add_geometry(body_mesh, node_name="MHR_Body_Remaining")
scene.add_geometry(head_mesh, node_name="Fresh_MICA_Head")

print("\n[5/5] Exporting...")

scene.export(OUTPUT)

report = {
    "status": "NATIVE_COORDINATE_DIAGNOSTIC",
    "coordinate_frame": "MHR original_vertices / native MICA alignment",
    "body_vertices": int(len(body_vertices)),
    "body_remaining_faces": int(len(body_remaining_faces)),
    "mica_vertices": int(len(head_vertices)),
    "mica_faces": int(len(head_faces)),
    "coordinate_transform_applied": False,
    "neck_stitched": False,
    "skinning_transferred": False,
    "original_assets_modified": False,
    "output": str(OUTPUT)
}

with open(OUT / "head_body_overlay_native_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))

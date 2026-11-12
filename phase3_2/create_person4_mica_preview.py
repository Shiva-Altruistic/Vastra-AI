from pathlib import Path
import numpy as np
import trimesh

root = Path.cwd()

body_path = root / "vastra-evaluation/vastra.glb"
head_path = root / "vastra-evaluation/mica-output/person4_alignment/mica_head_person4_aligned.obj"
out_path = root / "vastra-evaluation/mica-output/person4_alignment/person4_mica_overlay_preview.glb"

if not body_path.exists():
    raise FileNotFoundError(body_path)
if not head_path.exists():
    raise FileNotFoundError(head_path)

# Load the existing exported Person 4 body without modifying it.
body = trimesh.load(body_path, force="scene", process=False)
head = trimesh.load(head_path, force="mesh", process=False)

# MICA alignment is in native MHR coordinates.
# Convert the aligned head into the same exported coordinate space as vastra.glb.
R_export = np.diag([1.0, -1.0, -1.0])
t_export = np.array([-0.05790155, -0.89448446, -2.42272782])

head.vertices = head.vertices @ R_export.T + t_export

# Give the head a distinct diagnostic material.
head.visual.vertex_colors = np.tile(
    np.array([40, 190, 255, 255], dtype=np.uint8),
    (len(head.vertices), 1)
)

scene = trimesh.Scene()
for name, geometry in body.geometry.items():
    scene.add_geometry(
        geometry.copy(),
        geom_name=f"body_{name}",
        node_name=f"body_{name}"
    )

scene.add_geometry(
    head,
    geom_name="mica_head_aligned",
    node_name="mica_head_aligned"
)

scene.export(out_path)

print("Preview created:", out_path)
print("Body geometry count:", len(body.geometry))
print("MICA head vertices:", len(head.vertices))
print("MICA head faces:", len(head.faces))
print("Head bounds:", head.bounds.tolist())
print("Original vastra.glb was not modified.")

import numpy as np
import trimesh
from pathlib import Path

root = Path("vastra-evaluation/mica-output")
align = root / "person4_alignment"

vertices = np.load(
    align / "mica_head_person4_fresh_aligned_vertices.npy"
)

source = trimesh.load(
    root / "vastra_mica_head.obj",
    force="mesh",
    process=False
)

# Previously verified MHR native-to-export transformation.
R = np.diag([1.0, -1.0, -1.0])
t = np.array([-0.0579015486, -0.8944844613, -2.4227278224])

export_vertices = vertices @ R.T + t

mesh = trimesh.Trimesh(
    vertices=export_vertices,
    faces=np.asarray(source.faces),
    process=False
)

mesh.visual.face_colors = [190, 190, 200, 255]

output = align / "mica_person4_fresh_aligned_export.glb"
mesh.export(output)

print("Fresh aligned head preview exported")
print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Bounds:", mesh.bounds.tolist())
print("Watertight:", mesh.is_watertight)
print("Output:", output.resolve())

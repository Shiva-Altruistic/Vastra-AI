from pathlib import Path
import trimesh
import numpy as np

root = Path("vastra-evaluation/mica-output")

obj_path = root / "vastra_mica_head.obj"
glb_path = root / "vastra_mica_head_preview.glb"

if not obj_path.exists():
    raise FileNotFoundError(obj_path)

mesh = trimesh.load(obj_path, force="mesh", process=False)

if not isinstance(mesh, trimesh.Trimesh):
    raise TypeError("Expected a single triangular mesh")

mesh.visual.face_colors = [180, 180, 190, 255]

print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Watertight:", mesh.is_watertight)
print("Bounds:")
print("  Min:", mesh.bounds[0])
print("  Max:", mesh.bounds[1])
print("  Extent:", mesh.extents)
print("Connected components:", len(mesh.split(only_watertight=False)))

mesh.export(glb_path)

print("\nPreview exported:", glb_path.resolve())

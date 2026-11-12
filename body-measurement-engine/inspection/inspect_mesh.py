
import trimesh
import numpy as np
from pathlib import Path

base = Path("outputs")

for filename in ["person_person_0.glb", "person_person_0.obj"]:

    path = base / filename

    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    mesh_data = trimesh.load(path, force="scene")

    print("Scene geometry count:", len(mesh_data.geometry))

    for name, mesh in mesh_data.geometry.items():

        if not isinstance(mesh, trimesh.Trimesh):
            continue

        print("\nGeometry:", name)
        print("Vertices:", mesh.vertices.shape)
        print("Faces:", mesh.faces.shape)
        print("Watertight:", mesh.is_watertight)
        print("Bounds:\n", mesh.bounds)
        print("Extents:", mesh.extents)
        print("Center:", mesh.centroid)

        print("Vertex sample:")
        print(mesh.vertices[:5])

print("\nMESH INSPECTION COMPLETED")

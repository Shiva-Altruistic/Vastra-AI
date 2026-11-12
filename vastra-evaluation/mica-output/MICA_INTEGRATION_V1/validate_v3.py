import json
import struct
from pathlib import Path

import numpy as np
import trimesh

OUT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
GLB = OUT / "vastra_mica_mhr_candidate_v3.glb"

if not GLB.exists():
    raise FileNotFoundError(f"V3 GLB not found: {GLB}")

# Read GLB JSON metadata to check for skin and skeleton declarations.
raw = GLB.read_bytes()
magic, version, total_length = struct.unpack_from("<4sII", raw, 0)

if magic != b"glTF":
    raise RuntimeError("File is not a valid GLB.")

json_length, json_type = struct.unpack_from("<I4s", raw, 12)
if json_type != b"JSON":
    raise RuntimeError("GLB JSON chunk not found.")

gltf = json.loads(raw[20:20 + json_length].decode("utf-8").rstrip(" \t\r\n\0"))

print("\n========== GLB STRUCTURE ==========")
print("File size:", len(raw))
print("GLB version:", version)
print("Meshes:", len(gltf.get("meshes", [])))
print("Nodes:", len(gltf.get("nodes", [])))
print("Skins:", len(gltf.get("skins", [])))
print("Animations:", len(gltf.get("animations", [])))

for i, skin in enumerate(gltf.get("skins", [])):
    print(f"Skin {i}: joints={len(skin.get('joints', []))}")

# Load geometry without modifying it.
scene = trimesh.load(GLB, force="scene", process=False)

print("\n========== MESH VALIDATION ==========")

report = {
    "file": str(GLB),
    "glb_version": version,
    "gltf_mesh_count": len(gltf.get("meshes", [])),
    "node_count": len(gltf.get("nodes", [])),
    "skin_count": len(gltf.get("skins", [])),
    "animation_count": len(gltf.get("animations", [])),
    "geometry": []
}

for name, mesh in scene.geometry.items():
    if not isinstance(mesh, trimesh.Trimesh):
        continue

    # Count unique edges and their face incidence.
    edges = np.sort(mesh.edges, axis=1)
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)

    boundary_edges = int(np.sum(counts == 1))
    nonmanifold_edges = int(np.sum(counts > 2))

    components = mesh.split(only_watertight=False)

    item = {
        "name": str(name),
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "connected_components": int(len(components)),
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "euler_number": int(mesh.euler_number),
        "bounds": mesh.bounds.tolist()
    }

    report["geometry"].append(item)
    print(json.dumps(item, indent=2))

report["scene_bounds"] = scene.bounds.tolist()
report["status"] = (
    "VALIDATION_REQUIRES_REVIEW"
    if report["skin_count"] == 0
    else "SKIN_PRESENT_TOPOLOGY_REVIEW_REQUIRED"
)

report_path = OUT / "v3_validation_report.json"
report_path.write_text(json.dumps(report, indent=2))

print("\n========== RESULT ==========")
print("Scene bounds:", report["scene_bounds"])
print("Report:", report_path)
print("Status:", report["status"])

import json
import numpy as np
import trimesh
from pathlib import Path
from collections import Counter

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"
NPZ = np.load(ROOT / "vastra.npz")

vertices = NPZ["original_vertices"]
faces = NPZ["faces"]

mask_dir = Path("phase3_2/diagnostics/full_face_candidate")
vertex_mask = np.load(mask_dir / "full_face_vertex_mask.npy").astype(bool)
triangle_mask = np.load(mask_dir / "full_face_triangle_mask.npy").astype(bool)

mica = trimesh.load(
    OUT / "mica_head_person4_aligned.obj",
    force="mesh",
    process=False
)

# Verify selected faces and their relationship to the vertex mask.
selected_faces = faces[triangle_mask]
selected_vertex_ids = np.unique(selected_faces)
boundary_edges = trimesh.geometry.faces_to_edges(selected_faces)
edge_counts = Counter(map(tuple, np.sort(boundary_edges, axis=1)))
boundary = [edge for edge, count in edge_counts.items() if count == 1]

# Count mask vertices that are not used by selected triangles.
unused_mask_vertices = np.setdiff1d(
    np.flatnonzero(vertex_mask), selected_vertex_ids
)

report = {
    "source_mesh": {
        "vertices": int(len(vertices)),
        "faces": int(len(faces))
    },
    "full_face_candidate": {
        "selected_vertices": int(vertex_mask.sum()),
        "selected_triangles": int(triangle_mask.sum()),
        "unique_vertices_used_by_selected_triangles": int(len(selected_vertex_ids)),
        "mask_vertices_unused_by_selected_triangles": int(len(unused_mask_vertices)),
        "boundary_edges": int(len(boundary)),
        "boundary_vertices": int(len(set(v for e in boundary for v in e)))
    },
    "mica_mesh": {
        "vertices": int(len(mica.vertices)),
        "faces": int(len(mica.faces)),
        "watertight": bool(mica.is_watertight),
        "connected_components": int(len(mica.split(only_watertight=False))),
        "bounds": mica.bounds.tolist()
    },
    "status": "ANALYSIS_ONLY_NO_GEOMETRY_MODIFIED"
}

path = OUT / "integration_analysis.json"
path.write_text(json.dumps(report, indent=2))

print(json.dumps(report, indent=2))
print(f"\nSaved: {path}")

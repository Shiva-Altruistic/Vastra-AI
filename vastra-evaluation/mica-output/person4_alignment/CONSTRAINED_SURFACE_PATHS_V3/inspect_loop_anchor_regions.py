import json
from pathlib import Path
import numpy as np

BASE = Path("vastra-evaluation/mica-output/person4_alignment")
V3 = BASE / "CONSTRAINED_SURFACE_PATHS_V3"

data = np.load(V3 / "surface_paths_v3.npz")
V = data["refined_vertices"]
F = data["refined_faces"]
A = data["anchor_points"]
P = data["route_points"]

targets = [
    {"anchor": 9, "route": [33, 34, 35]},
    {"anchor": 12, "route": [43, 44, 45]},
    {"anchor": 21, "route": [77, 78, 79]}
]

reports = []

for item in targets:
    anchor_id = item["anchor"]
    anchor = A[anchor_id]
    route_ids = item["route"]

    # Nearby mesh vertices.
    distances = np.linalg.norm(V - anchor, axis=1)
    nearby = np.argsort(distances)[:20]

    # Faces containing any of the closest vertices.
    nearby_faces = np.where(
        np.isin(F, nearby).any(axis=1)
    )[0]

    reports.append({
        "anchor_id": anchor_id,
        "anchor_position": anchor.tolist(),
        "route_indices": route_ids,
        "route_points": P[route_ids].tolist(),
        "nearest_mesh_vertices": [
            {
                "vertex_id": int(i),
                "distance_mm": float(distances[i] * 1000),
                "position": V[i].tolist()
            }
            for i in nearby[:10]
        ],
        "nearby_face_count": int(len(nearby_faces)),
        "nearby_face_ids": nearby_faces[:100].tolist()
    })

out = V3 / "problematic_anchor_regions.json"
out.write_text(json.dumps(reports, indent=2))

print(json.dumps(reports, indent=2))
print("\nSaved:", out)

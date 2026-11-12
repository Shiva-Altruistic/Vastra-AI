import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V4 = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"
V2 = ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy"
CANDIDATE = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION/candidate_81.npy"
REFINEMENT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/global_contour_refinement_v1.npy"

OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/INSPECTION"
OUT.mkdir(parents=True, exist_ok=True)

scene = trimesh.Scene()

data = np.load(V4)
vertices = data["refined_vertices"].astype(np.float64)
faces = data["refined_faces"].astype(np.int64)

v2 = np.load(V2).astype(np.float64)
candidate = np.load(CANDIDATE).astype(np.float64)
full_refinement = np.load(REFINEMENT).astype(np.float64)

if v2.shape != (120, 3) or candidate.shape != (120, 3):
    raise ValueError("Expected both contours to have shape (120,3).")

# Main Person 4 refined MHR surface.
body = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
body.visual.face_colors = np.tile(
    np.array([180, 185, 195, 255], dtype=np.uint8),
    (len(faces), 1)
)
scene.add_geometry(body, geom_name="Person4_Refined_MHR_Surface")

def add_sphere(name, point, radius, color):
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    mesh.apply_translation(point)
    mesh.visual.vertex_colors = np.tile(
        np.asarray(color, dtype=np.uint8), (len(mesh.vertices), 1)
    )
    scene.add_geometry(mesh, geom_name=name)

def add_tube(name, points, radius, color):
    pieces = []
    for a, b in zip(points[:-1], points[1:]):
        direction = b-a
        length = np.linalg.norm(direction)
        if length < 1e-9:
            continue

        cylinder = trimesh.creation.cylinder(
            radius=radius, height=length, sections=8
        )
        z = np.array([0.0, 0.0, 1.0])
        direction = direction / length
        cross = np.cross(z, direction)
        dot = np.clip(np.dot(z, direction), -1.0, 1.0)

        if np.linalg.norm(cross) < 1e-10:
            rotation = np.eye(4)
            if dot < 0:
                rotation[:3, :3] = trimesh.transformations.rotation_matrix(
                    np.pi, [1, 0, 0]
                )[:3, :3]
        else:
            rotation = trimesh.geometry.align_vectors(z, direction)

        cylinder.apply_transform(rotation)
        cylinder.apply_translation((a+b)/2)
        cylinder.visual.vertex_colors = np.tile(
            np.asarray(color, dtype=np.uint8),
            (len(cylinder.vertices), 1)
        )
        pieces.append(cylinder)

    if pieces:
        combined = trimesh.util.concatenate(pieces)
        scene.add_geometry(combined, geom_name=name)

# Full contour overlay.
add_tube(
    "V2_Original_Tangent_Contour_CYAN",
    v2, 0.00065, [0, 190, 255, 255]
)
add_tube(
    "Candidate_81_Contour_GREEN",
    candidate, 0.0010, [30, 230, 90, 255]
)

# Highlight points 97–103 on both contours.
for i in range(97, 104):
    add_sphere(
        f"V2_Point_{i:03d}_CYAN",
        v2[i], 0.0020, [0, 190, 255, 255]
    )
    add_sphere(
        f"Candidate81_Point_{i:03d}_GREEN",
        candidate[i], 0.00135, [30, 230, 90, 255]
    )

# Rejected point-100 movement from the full local refinement.
rejected_position = full_refinement[100]
original_position = v2[100]

add_sphere(
    "Rejected_GlobalV1_Point100_RED",
    rejected_position, 0.0030, [255, 35, 35, 255]
)
add_tube(
    "Rejected_Point100_Displacement",
    np.vstack([original_position, rejected_position]),
    0.00065, [255, 35, 35, 255]
)

# Show the fixed targets as small yellow markers.
target_indices = [
    0, 5, 10, 14, 18, 22, 26, 28, 31, 34,
    37, 41, 44, 47, 50, 53, 56, 60, 64, 69,
    73, 78, 83, 87, 91, 95, 99, 104, 109, 114
]
for target_id, idx in enumerate(target_indices):
    add_sphere(
        f"Fixed_Target_{target_id:02d}_Point_{idx:03d}",
        v2[idx], 0.0015, [255, 210, 0, 255]
    )

glb_path = OUT / "person4_contour_v2_vs_candidate81.glb"
scene.export(glb_path)

# Reopen the GLB to verify it was exported successfully.
check = trimesh.load(glb_path, force="scene")
if len(check.geometry) == 0:
    raise RuntimeError("Exported GLB contains no geometry.")

report = {
    "output": str(glb_path),
    "file_size_bytes": glb_path.stat().st_size,
    "geometry_count": len(check.geometry),
    "body_vertices": len(vertices),
    "body_faces": len(faces),
    "v2_points": len(v2),
    "candidate81_points": len(candidate),
    "highlighted_region": "points 97–103",
    "rejected_point100_displacement_mm": float(
        np.linalg.norm(rejected_position-original_position)*1000
    ),
    "candidate81_movement_indices": np.where(
        np.linalg.norm(candidate-v2, axis=1)*1000 > 0.001
    )[0].tolist(),
}
(OUT / "inspection_export_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nGLB EXPORT VERIFIED")
print(json.dumps(report, indent=2))

import json
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/INSPECTION/CLOSEUP"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz")
vertices = data["refined_vertices"].astype(float)
faces = data["refined_faces"].astype(int)

v2 = np.load(
    ROOT / "MICA_MHR_TANGENT_ROUTES_V2/tangent_coordinated_route_points_v2.npy"
)
candidate = np.load(
    ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/ABLATION/candidate_81.npy"
)
full_v1 = np.load(
    ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1/global_contour_refinement_v1.npy"
)

# Focus on the local contour around points 94–105.
start, end = 90, 108
local_points = v2[start:end+1]

# Include a 30 mm margin around the local contour.
margin = 0.030
lo = local_points.min(axis=0) - margin
hi = local_points.max(axis=0) + margin

face_centers = vertices[faces].mean(axis=1)
keep_faces = np.all((face_centers >= lo) & (face_centers <= hi), axis=1)
patch_faces = faces[keep_faces]

if len(patch_faces) == 0:
    raise RuntimeError("No MHR surface faces found in the close-up region.")

used = np.unique(patch_faces)
remap = np.full(len(vertices), -1, dtype=int)
remap[used] = np.arange(len(used))
patch = trimesh.Trimesh(
    vertices=vertices[used],
    faces=remap[patch_faces],
    process=False
)
patch.visual.face_colors = np.tile(
    np.array([185, 190, 200, 255], dtype=np.uint8),
    (len(patch.faces), 1)
)

scene = trimesh.Scene()
scene.add_geometry(patch, geom_name="MHR_Neck_Local_Surface_Patch")

def add_sphere(name, point, radius, color):
    obj = trimesh.creation.icosphere(subdivisions=2, radius=radius)
    obj.apply_translation(point)
    obj.visual.vertex_colors = np.tile(
        np.asarray(color, dtype=np.uint8), (len(obj.vertices), 1)
    )
    scene.add_geometry(obj, geom_name=name)

def add_tube(name, points, radius, color):
    pieces = []
    for a, b in zip(points[:-1], points[1:]):
        delta = b-a
        length = np.linalg.norm(delta)
        if length < 1e-10:
            continue
        obj = trimesh.creation.cylinder(radius=radius, height=length, sections=10)
        transform = trimesh.geometry.align_vectors([0, 0, 1], delta/length)
        obj.apply_transform(transform)
        obj.apply_translation((a+b)/2)
        obj.visual.vertex_colors = np.tile(
            np.asarray(color, dtype=np.uint8), (len(obj.vertices), 1)
        )
        pieces.append(obj)
    if pieces:
        scene.add_geometry(
            trimesh.util.concatenate(pieces), geom_name=name
        )

# Show only the local contour portion.
add_tube(
    "V2_Original_Cyan",
    v2[start:end+1],
    0.00075,
    [0, 190, 255, 255]
)
add_tube(
    "Candidate81_Green",
    candidate[start:end+1],
    0.00115,
    [30, 230, 90, 255]
)

# Numbered point markers; indices are encoded in object names.
for i in range(94, 104):
    add_sphere(
        f"V2_Point_{i:03d}_Cyan",
        v2[i],
        0.0017,
        [0, 190, 255, 255]
    )
    add_sphere(
        f"Candidate81_Point_{i:03d}_Green",
        candidate[i],
        0.00115,
        [30, 230, 90, 255]
    )

# Show the rejected point-100 displacement.
add_sphere(
    "Rejected_Point100_Red",
    full_v1[100],
    0.0027,
    [255, 35, 35, 255]
)
add_tube(
    "Rejected_Point100_Displacement_Red",
    np.vstack([v2[100], full_v1[100]]),
    0.00055,
    [255, 35, 35, 255]
)

# Highlight the fixed target at contour index 99.
add_sphere(
    "Fixed_Target_26_Yellow",
    v2[99],
    0.0021,
    [255, 210, 0, 255]
)

path = OUT / "neck_contour_points_94_103_closeup.glb"
scene.export(path)

check = trimesh.load(path, force="scene")
report = {
    "file": str(path),
    "file_size_bytes": path.stat().st_size,
    "geometry_count": len(check.geometry),
    "surface_patch_faces": int(len(patch_faces)),
    "surface_patch_vertices": int(len(used)),
    "highlighted_contour_indices": list(range(94, 104)),
    "candidate81_differs_from_v2_in_region": bool(
        np.any(np.linalg.norm(candidate[94:104]-v2[94:104], axis=1) > 1e-10)
    ),
    "rejected_point100_movement_mm": float(
        np.linalg.norm(full_v1[100]-v2[100])*1000
    ),
}
(OUT / "closeup_export_report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))

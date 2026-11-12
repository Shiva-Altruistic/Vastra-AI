from pathlib import Path
import json
import numpy as np
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
OUT = ROOT / "MICA_MHR_OVERLAY_V5"
OUT.mkdir(parents=True, exist_ok=True)

BODY_FILE = Path("vastra-evaluation/vastra.npz")
MICA_FILE = ROOT / "mica_head_person4_fresh_aligned.obj"
V4_FILE = ROOT / "CONSTRAINED_SURFACE_PATHS_V4/surface_paths_v4.npz"

for path in [BODY_FILE, MICA_FILE, V4_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"Required file missing: {path}")

# ---------------------------------------------------------
# 1. Load original Person 4 MHR geometry in native coordinates
# ---------------------------------------------------------
body_data = np.load(BODY_FILE, allow_pickle=True)

body_vertices = body_data["original_vertices"].astype(np.float64)
body_faces = body_data["faces"].astype(np.int64)

if body_vertices.ndim != 2 or body_vertices.shape[1] != 3:
    raise ValueError("Invalid original Person 4 vertex array.")

if body_faces.ndim != 2 or body_faces.shape[1] != 3:
    raise ValueError("Invalid Person 4 face array.")

body = trimesh.Trimesh(
    vertices=body_vertices,
    faces=body_faces,
    process=False
)
body.visual.face_colors = [155, 185, 220, 75]

# ---------------------------------------------------------
# 2. Load fresh MICA head aligned to Person 4 native MHR
# ---------------------------------------------------------
mica_loaded = trimesh.load(MICA_FILE, force="mesh", process=False)

if not isinstance(mica_loaded, trimesh.Trimesh):
    raise TypeError("MICA OBJ did not load as a triangular mesh.")

mica = mica_loaded.copy()
mica.visual.face_colors = [80, 190, 255, 235]

# ---------------------------------------------------------
# 3. Load V4 boundary route and refined MHR surface
# ---------------------------------------------------------
v4 = np.load(V4_FILE)

route = v4["route_points"].astype(np.float64)
anchors = v4["anchors"].astype(np.float64)

refined_vertices = v4["refined_vertices"].astype(np.float64)
refined_faces = v4["refined_faces"].astype(np.int64)

if len(route) < 3 or len(anchors) != 30:
    raise ValueError("Unexpected V4 route or anchor data.")

# ---------------------------------------------------------
# 4. Coordinate and geometry diagnostics
# ---------------------------------------------------------
def bounds(vertices):
    return {
        "min": vertices.min(axis=0).tolist(),
        "max": vertices.max(axis=0).tolist(),
        "center": vertices.mean(axis=0).tolist()
    }

body_bounds = bounds(body_vertices)
mica_bounds = bounds(np.asarray(mica.vertices))
route_bounds = bounds(route)

# Check that the V4 route is located close to the original MHR surface.
body_tree = trimesh.proximity.ProximityQuery(body)
closest, distances, triangle_ids = body_tree.on_surface(route)

route_to_body = distances * 1000

# ---------------------------------------------------------
# 5. Create scene without modifying source geometry
# ---------------------------------------------------------
scene = trimesh.Scene()

scene.add_geometry(
    body,
    node_name="PERSON4_ORIGINAL_MHR_BODY"
)

scene.add_geometry(
    mica,
    node_name="MICA_ALIGNED_HEAD"
)

# Refined surface is included as a hidden-reference-style visual
# only if needed for route interpretation. The original body remains
# the primary body geometry.
route_parts = []

for i, (a, b) in enumerate(zip(route[:-1], route[1:])):
    direction = b - a
    length = np.linalg.norm(direction)

    if length < 1e-9:
        continue

    cylinder = trimesh.creation.cylinder(
        radius=0.0014,
        height=length,
        sections=8
    )

    transform = trimesh.geometry.align_vectors(
        [0, 0, 1],
        direction / length
    )
    transform[:3, 3] = (a + b) / 2
    cylinder.apply_transform(transform)

    cylinder.visual.face_colors = [255, 65, 35, 255]
    route_parts.append(cylinder)

for i, part in enumerate(route_parts):
    scene.add_geometry(
        part,
        node_name=f"V4_BOUNDARY_SEGMENT_{i:03d}"
    )

# Green spheres mark the 30 ordered boundary anchors.
for i, point in enumerate(anchors):
    marker = trimesh.creation.icosphere(
        subdivisions=1,
        radius=0.0025
    )
    marker.apply_translation(point)
    marker.visual.face_colors = [40, 255, 100, 255]

    scene.add_geometry(
        marker,
        node_name=f"V4_ANCHOR_{i:02d}"
    )

# ---------------------------------------------------------
# 6. Export
# ---------------------------------------------------------
glb_path = OUT / "person4_mica_mhr_overlay_v5.glb"
scene.export(glb_path)

# Save component geometry separately for independent inspection.
mica.export(OUT / "mica_head_aligned_v5.obj")
body.export(OUT / "person4_original_mhr_v5.obj")

report = {
    "version": "V5_MICA_PERSON4_MHR_ANATOMICAL_OVERLAY",
    "status": "OVERLAY_EXPORTED_REQUIRES_VISUAL_REVIEW",
    "coordinate_system": "Person 4 native MHR coordinates",
    "body": {
        "source": str(BODY_FILE),
        "vertices": int(len(body_vertices)),
        "faces": int(len(body_faces)),
        "bounds": body_bounds
    },
    "mica_head": {
        "source": str(MICA_FILE),
        "vertices": int(len(mica.vertices)),
        "faces": int(len(mica.faces)),
        "bounds": mica_bounds
    },
    "v4_boundary": {
        "source": str(V4_FILE),
        "route_points": int(len(route)),
        "anchors": int(len(anchors)),
        "bounds": route_bounds,
        "minimum_distance_to_original_body_mm": float(route_to_body.min()),
        "mean_distance_to_original_body_mm": float(route_to_body.mean()),
        "maximum_distance_to_original_body_mm": float(route_to_body.max())
    },
    "color_legend": {
        "body": "Translucent blue",
        "mica_head": "Cyan",
        "v4_boundary": "Orange/red",
        "anchors": "Green"
    },
    "preservation": {
        "original_body_modified": False,
        "mica_source_modified": False,
        "skeleton_modified": False,
        "mesh_cutting_performed": False,
        "welding_performed": False
    },
    "glb": str(glb_path)
}

with open(OUT / "v5_overlay_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\n========== V5 OVERLAY RESULT ==========")
print("Body vertices:", len(body_vertices))
print("Body faces:", len(body_faces))
print("MICA vertices:", len(mica.vertices))
print("MICA faces:", len(mica.faces))
print("V4 route points:", len(route))
print("V4 anchors:", len(anchors))

print("\nV4 route distance to original body (mm):")
print("Minimum:", round(route_to_body.min(), 4))
print("Mean:", round(route_to_body.mean(), 4))
print("Maximum:", round(route_to_body.max(), 4))

print("\nMICA bounds:", mica_bounds)
print("\nExport:", glb_path)
print("Report:", OUT / "v5_overlay_report.json")
print("\nOriginal geometry and skeleton preserved.")
print("No mesh cutting, welding, or integration performed.")

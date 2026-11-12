from pathlib import Path
import trimesh
import numpy as np
import json

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")

CUT = (
    ROOT / "MICA_MHR_GLOBAL_CONTOUR_REFINEMENT_V1"
    / "CUT_SIMULATION_V1"
)

BRIDGE = CUT / "TRANSITION_GEOMETRY_V2/transition_bridge_v2.obj"
REGION0 = CUT / "region_00.ply"
REGION1 = CUT / "region_01.ply"
MICA = ROOT / "mica_head_person4_fresh_aligned.obj"

OUT = CUT / "ANATOMY_INSPECTION_V1"
OUT.mkdir(parents=True, exist_ok=True)


def load(path, name, color):
    if not path.exists():
        raise FileNotFoundError(path)

    mesh = trimesh.load(path, force="mesh", process=False)

    if not isinstance(mesh, trimesh.Trimesh):
        raise RuntimeError(f"Invalid mesh: {path}")

    mesh = mesh.copy()
    mesh.visual.vertex_colors = np.tile(
        np.asarray(color, dtype=np.uint8),
        (len(mesh.vertices), 1)
    )

    print(
        f"{name}: {len(mesh.vertices)} vertices, "
        f"{len(mesh.faces)} faces"
    )

    return mesh


# Distinct colors with transparency for overlapping surfaces.
mica = load(MICA, "MICA head", [40, 190, 255, 175])
head_region = load(REGION0, "MHR head-side region", [255, 145, 40, 125])
body_region = load(REGION1, "MHR body-side region", [120, 170, 190, 105])
bridge = load(BRIDGE, "V2 bridge", [255, 40, 180, 255])

scene = trimesh.Scene()

scene.add_geometry(mica, node_name="MICA_HEAD")
scene.add_geometry(head_region, node_name="MHR_HEAD_SIDE_REGION")
scene.add_geometry(body_region, node_name="MHR_BODY_SIDE_REGION")
scene.add_geometry(bridge, node_name="TRANSITION_BRIDGE_V2")

glb_path = OUT / "vastra_complete_anatomy_inspection.glb"
scene.export(glb_path)

report = {
    "scene": str(glb_path),
    "components": {
        "MICA_HEAD": {
            "vertices": len(mica.vertices),
            "faces": len(mica.faces)
        },
        "MHR_HEAD_SIDE_REGION": {
            "vertices": len(head_region.vertices),
            "faces": len(head_region.faces)
        },
        "MHR_BODY_SIDE_REGION": {
            "vertices": len(body_region.vertices),
            "faces": len(body_region.faces)
        },
        "TRANSITION_BRIDGE_V2": {
            "vertices": len(bridge.vertices),
            "faces": len(bridge.faces)
        }
    },
    "source_geometry_modified": False,
    "meshes_welded": False,
    "skeleton_modified": False
}

report_path = OUT / "inspection_scene_report.json"
report_path.write_text(json.dumps(report, indent=2))

print("\nANATOMY INSPECTION SCENE CREATED")
print(glb_path)
print(report_path)
print("\nAll components remain separate.")

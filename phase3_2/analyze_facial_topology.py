import json
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
from collections import defaultdict

NPZ_PATH = (
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "sam_output/person_person_0.npz"
)
GLB_PATH = "avatar-viewer/public/models/person_3_rigged.glb"
OUT = Path("phase3_2/diagnostics")
OUT.mkdir(parents=True, exist_ok=True)

names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]

data = np.load(NPZ_PATH)
mesh = trimesh.load(GLB_PATH, force="mesh", process=False)

vertices = np.asarray(mesh.vertices)
faces = np.asarray(mesh.faces)
keypoints = np.asarray(data["pred_keypoints_3d"])
camera = np.asarray(data["camera_translation"]).reshape(3)

C = np.diag([1.0, -1.0, -1.0])
anchors = (keypoints[:5] + camera) @ C

# Find nearest mesh vertex for each anatomical anchor.
tree = cKDTree(vertices)
distances, anchor_indices = tree.query(anchors)

# Build vertex adjacency from mesh triangles.
adjacency = [set() for _ in range(len(vertices))]
for a, b, c in faces:
    adjacency[a].update((b, c))
    adjacency[b].update((a, c))
    adjacency[c].update((a, b))

# Connected components.
component_ids = np.full(len(vertices), -1, dtype=np.int32)
components = []
component_id = 0

for start in range(len(vertices)):
    if component_ids[start] != -1:
        continue

    stack = [start]
    component_ids[start] = component_id
    members = []

    while stack:
        current = stack.pop()
        members.append(current)

        for neighbor in adjacency[current]:
            if component_ids[neighbor] == -1:
                component_ids[neighbor] = component_id
                stack.append(neighbor)

    components.append(np.asarray(members, dtype=np.int32))
    component_id += 1

# Face connectivity: each triangle belongs to a vertex component.
face_components = component_ids[faces[:, 0]]

report = {
    "mesh_vertex_count": int(len(vertices)),
    "mesh_face_count": int(len(faces)),
    "connected_component_count": int(len(components)),
    "components": [],
    "anchors": []
}

for cid, members in enumerate(components):
    component_faces = np.where(face_components == cid)[0]
    v = vertices[members]

    report["components"].append({
        "component_id": cid,
        "vertex_count": int(len(members)),
        "face_count": int(len(component_faces)),
        "bounds_min": v.min(axis=0).tolist(),
        "bounds_max": v.max(axis=0).tolist()
    })

for i, name in enumerate(names):
    vi = int(anchor_indices[i])
    cid = int(component_ids[vi])

    report["anchors"].append({
        "name": name,
        "keypoint": anchors[i].tolist(),
        "nearest_vertex_index": vi,
        "nearest_vertex": vertices[vi].tolist(),
        "distance": float(distances[i]),
        "component_id": cid,
        "component_vertex_count": int(len(components[cid]))
    })

# Analyze distances between facial anchors.
anchor_distance_matrix = np.linalg.norm(
    anchors[:, None, :] - anchors[None, :, :], axis=2
)

report["anchor_distance_matrix"] = {
    names[i]: {
        names[j]: float(anchor_distance_matrix[i, j])
        for j in range(len(names))
    }
    for i in range(len(names))
}

report_path = OUT / "facial_topology_report.json"
report_path.write_text(json.dumps(report, indent=2))

print("========== MESH TOPOLOGY ==========")
print("Vertices:", len(vertices))
print("Faces:", len(faces))
print("Connected components:", len(components))

for item in report["components"]:
    print(
        f"\nComponent {item['component_id']}: "
        f"{item['vertex_count']} vertices, "
        f"{item['face_count']} faces"
    )
    print("Bounds min:", item["bounds_min"])
    print("Bounds max:", item["bounds_max"])

print("\n========== FACIAL ANCHORS ==========")
for item in report["anchors"]:
    print(f"\n{item['name']}")
    print("Vertex:", item["nearest_vertex_index"])
    print("Distance:", item["distance"])
    print("Component:", item["component_id"])
    print("Component vertices:", item["component_vertex_count"])

print("\n========== ANCHOR DISTANCES ==========")
for i, name in enumerate(names):
    print(name, anchor_distance_matrix[i].round(5).tolist())

print("\nReport saved:", report_path)

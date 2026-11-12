import json
import struct
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

BASE = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
OUT = BASE / "RIGGED_GLB_V1"
SOURCE_GLB = BASE / "NECK_STITCH_V2/vastra_neck_stitched_v2.glb"
WEIGHT_FILE = BASE / "NECK_STITCH_V2/vastra_rig_weights_v1.npz"

OUT.mkdir(parents=True, exist_ok=True)

def read_glb(path):
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data)

    offset = 12
    doc, binary = None, b""
    while offset < length:
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == 0x4E4F534A:
            doc = json.loads(chunk.decode("utf-8"))
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size

    assert doc is not None
    return doc, binary

def write_glb(path, doc, binary):
    doc_bytes = json.dumps(doc, separators=(",", ":")).encode()
    doc_bytes += b" " * ((-len(doc_bytes)) % 4)
    binary += b"\0" * ((-len(binary)) % 4)

    json_chunk = struct.pack("<II", len(doc_bytes), 0x4E4F534A) + doc_bytes
    bin_chunk = struct.pack("<II", len(binary), 0x004E4942) + binary
    total = 12 + len(json_chunk) + len(bin_chunk)

    path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, total)
        + json_chunk + bin_chunk
    )

def add_accessor(doc, binary, array, component_type, accessor_type, target=None):
    array = np.ascontiguousarray(array)
    binary += b"\0" * ((-len(binary)) % 4)
    offset = len(binary)
    raw = array.tobytes()
    binary += raw

    view = {
        "buffer": 0,
        "byteOffset": offset,
        "byteLength": len(raw)
    }
    if target is not None:
        view["target"] = target

    view_id = len(doc.setdefault("bufferViews", []))
    doc["bufferViews"].append(view)

    accessor = {
        "bufferView": view_id,
        "byteOffset": 0,
        "componentType": component_type,
        "count": len(array),
        "type": accessor_type
    }
    accessor_id = len(doc.setdefault("accessors", []))
    doc["accessors"].append(accessor)
    return binary, accessor_id

def state_inverse(state):
    t = state[:3].astype(np.float64)
    q = state[3:7].astype(np.float64)
    s = float(state[7])
    q /= np.linalg.norm(q)
    qi = np.array([-q[0], -q[1], -q[2], q[3]])
    rotated = Rotation.from_quat(qi).apply(t)
    return np.r_[-rotated / s, qi, 1.0 / s]

def state_matrix(state):
    t = state[:3]
    q = state[3:7]
    s = float(state[7])
    q = q / np.linalg.norm(q)

    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(q).as_matrix() * s
    M[:3, 3] = t
    return M

def decompose(M):
    A = M[:3, :3]
    scale = np.linalg.det(A) ** (1.0 / 3.0)
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid joint transform scale")

    R = A / scale
    if not np.allclose(R.T @ R, np.eye(3), atol=2e-4):
        raise RuntimeError("Joint transform is not a valid rotation")

    q = Rotation.from_matrix(R).as_quat()
    return M[:3, 3].tolist(), q.tolist(), [float(scale)] * 3

# Load skinning data.
with np.load(WEIGHT_FILE) as w:
    joint_indices = w["joint_indices"].astype(np.uint16)
    skin_weights = w["skin_weights"].astype(np.float32)
    joint_names = w["joint_names"].tolist()
    parents = w["joint_parents"].astype(int)
    inverse_bind_states = w["inverse_bind_pose"].astype(np.float64)
    body_count = int(w["body_vertex_count"])
    mica_count = int(w["mica_vertex_count"])

assert joint_indices.shape == (23568, 8)
assert skin_weights.shape == (23568, 8)
assert len(joint_names) == 127
assert len(parents) == 127
assert np.all(joint_indices < 127)
assert np.allclose(skin_weights.sum(axis=1), 1.0, atol=1e-5)

# Build global bind transforms directly from original MHR predictions.
POSE_FILE = Path("vastra-evaluation/vastra.npz")
with np.load(POSE_FILE) as pose:
    joint_positions = pose["pred_joint_coords"].astype(np.float64)
    joint_rotations = pose["pred_global_rots"].astype(np.float64)

assert joint_positions.shape == (127, 3)
assert joint_rotations.shape == (127, 3, 3)

global_m = []
for i in range(127):
    M = np.eye(4)
    M[:3, :3] = joint_rotations[i]
    M[:3, 3] = joint_positions[i]
    global_m.append(M)

# Original MHR coordinates -> accepted stitched GLB coordinates.
C = np.eye(4)
C[:3, :3] = np.array([
    [1.0,  0.0,  0.0],
    [0.0,  0.0, -1.0],
    [0.0, -1.0,  0.0]
])
C[:3, 3] = np.array([
    -0.05790154864113131,
     2.4227278223645987,
    -0.8944844612772209
])
C_inv = np.linalg.inv(C)

# Convert all global joint transforms into the GLB mesh coordinate frame.
# Convert joint transforms correctly:
# C includes axis conversion and world translation.
# D contains only the axis conversion for joint-local coordinates.
D = np.eye(4)
D[:3, :3] = C[:3, :3]
D_inv = np.linalg.inv(D)

# Correct the additional glTF-to-Blender skeleton axis conversion.
# The imported skeleton currently maps (x, y, z) to (x, -z, y).
# Apply the inverse basis conversion to skeleton global transforms.
B = np.eye(4)
B[:3, :3] = np.array([
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
    [0.0, -1.0, 0.0]
])

global_glb = [B @ C @ M @ D_inv for M in global_m]

# Derive local transforms from the converted global hierarchy.
local_glb = []
for i, parent in enumerate(parents):
    if parent < 0:
        local_glb.append(global_glb[i])
    else:
        local_glb.append(np.linalg.inv(global_glb[parent]) @ global_glb[i])

# Validate hierarchy reconstruction.
rebuilt = []
for i, parent in enumerate(parents):
    if parent < 0:
        rebuilt.append(local_glb[i])
    else:
        rebuilt.append(rebuilt[parent] @ local_glb[i])

hierarchy_error = max(
    float(np.max(np.abs(rebuilt[i] - global_glb[i])))
    for i in range(127)
)
if hierarchy_error > 1e-5:
    raise RuntimeError(f"Hierarchy validation failed: {hierarchy_error}")

# Inverse bind matrices in glTF column-major layout.
inverse_bind = np.stack([np.linalg.inv(M) for M in global_glb])
ibm_data = np.stack([M.flatten(order="F") for M in inverse_bind]).astype("<f4")

# Read original GLB without changing its existing geometry or materials.
doc, binary = read_glb(SOURCE_GLB)
assert len(doc["buffers"]) == 1, "Expected one GLB buffer"
binary = binary[:doc["buffers"][0]["byteLength"]]

mesh_id = next(
    i for i, mesh in enumerate(doc["meshes"])
    if mesh.get("name") == "MHR_BODY_WITH_MICA_HEAD_STITCHED"
)
mesh_node_id = next(
    i for i, node in enumerate(doc["nodes"])
    if node.get("mesh") == mesh_id
)
mesh = doc["meshes"][mesh_id]

# Add the eight influences as two glTF attribute sets.
joints0 = joint_indices[:, :4].astype("<u2")
joints1 = joint_indices[:, 4:].astype("<u2")
weights0 = skin_weights[:, :4].astype("<f4")
weights1 = skin_weights[:, 4:].astype("<f4")

binary, j0 = add_accessor(doc, binary, joints0, 5123, "VEC4", 34962)
binary, j1 = add_accessor(doc, binary, joints1, 5123, "VEC4", 34962)
binary, w0 = add_accessor(doc, binary, weights0, 5126, "VEC4", 34962)
binary, w1 = add_accessor(doc, binary, weights1, 5126, "VEC4", 34962)
binary, ibm = add_accessor(doc, binary, ibm_data, 5126, "MAT4")

for primitive in mesh["primitives"]:
    attrs = primitive.setdefault("attributes", {})
    attrs["JOINTS_0"] = j0
    attrs["WEIGHTS_0"] = w0
    attrs["JOINTS_1"] = j1
    attrs["WEIGHTS_1"] = w1

# Append the 127 joint nodes.
nodes = doc["nodes"]
joint_node_ids = [len(nodes) + i for i in range(127)]

for i, name in enumerate(joint_names):
    translation, rotation, scale = decompose(local_glb[i])
    node = {
        "name": name,
        "translation": translation,
        "rotation": rotation
    }
    if not np.allclose(scale, [1, 1, 1], atol=1e-6):
        node["scale"] = scale

    children = [
        joint_node_ids[c]
        for c, parent in enumerate(parents)
        if parent == i
    ]
    if children:
        node["children"] = children
    nodes.append(node)

root_joint = next(i for i, p in enumerate(parents) if p < 0)
doc.setdefault("scenes", [{"nodes": []}])
scene_id = doc.get("scene", 0)
doc["scenes"][scene_id].setdefault("nodes", []).append(
    joint_node_ids[root_joint]
)

# Attach skin to the integrated mesh only.
doc.setdefault("skins", []).append({
    "name": "Vastra_MHR_Skin_V1",
    "inverseBindMatrices": ibm,
    "skeleton": joint_node_ids[root_joint],
    "joints": joint_node_ids
})
nodes[mesh_node_id]["skin"] = len(doc["skins"]) - 1

doc["buffers"][0]["byteLength"] = len(binary)

output = OUT / "vastra_rigged_v5.glb"
write_glb(output, doc, binary)

# Re-read and validate the exported GLB.
check, check_binary = read_glb(output)
assert len(check["skins"][0]["joints"]) == 127
assert check["nodes"][mesh_node_id]["skin"] == 0

for key in ["JOINTS_0", "WEIGHTS_0", "JOINTS_1", "WEIGHTS_1"]:
    assert key in check["meshes"][mesh_id]["primitives"][0]["attributes"]

report = {
    "status": "RIGGED_GLB_V5_EXPORTED_STRUCTURAL_VALIDATION_PASSED",
    "output": str(output),
    "mesh_vertices": 23568,
    "body_vertices": body_count,
    "mica_vertices": mica_count,
    "joint_count": 127,
    "influences_per_vertex": 8,
    "hierarchy_error": hierarchy_error,
    "auxiliary_meshes_preserved": [
        m["name"] for i, m in enumerate(check["meshes"])
        if i != mesh_id
    ],
    "blender_deformation_test": "PENDING"
}

(OUT / "rigged_glb_v5_report.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report, indent=2))

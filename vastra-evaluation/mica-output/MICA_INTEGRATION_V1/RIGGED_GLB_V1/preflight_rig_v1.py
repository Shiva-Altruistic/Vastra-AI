import json
import numpy as np
from pathlib import Path
import trimesh

BASE = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
OUT = BASE / "RIGGED_GLB_V1"
WEIGHTS = BASE / "NECK_STITCH_V2/vastra_rig_weights_v1.npz"
MHR = BASE / "person4_mhr_skinning.npz"
GLB = BASE / "NECK_STITCH_V2/vastra_neck_stitched_v2.glb"

def quat_rotate(q, v):
    xyz = q[:3]
    uv = np.cross(xyz, v)
    uuv = np.cross(xyz, uv)
    return v + 2.0 * (q[3] * uv + uuv)

def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz
    ])

def state_inverse(s):
    t, q, scale = s[:3], s[3:7], s[7]
    q = q / np.linalg.norm(q)
    qi = np.array([-q[0], -q[1], -q[2], q[3]])
    si = 1.0 / scale
    ti = -si * quat_rotate(qi, t)
    return np.r_[ti, qi, si]

def state_compose(a, b):
    ta, qa, sa = a[:3], a[3:7], a[7]
    tb, qb, sb = b[:3], b[3:7], b[7]
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    return np.r_[ta + sa * quat_rotate(qa, tb),
                 quat_mul(qa, qb), sa * sb]

def state_matrix(s):
    t, q, scale = s[:3], s[3:7], s[7]
    q = q / np.linalg.norm(q)
    x, y, z, w = q
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
    ])
    M = np.eye(4)
    M[:3, :3] = scale * R
    M[:3, 3] = t
    return M

with np.load(WEIGHTS) as w, np.load(MHR) as m:
    joints = w["joint_indices"]
    skin_weights = w["skin_weights"]
    names = w["joint_names"].tolist()
    parents = w["joint_parents"]
    inverse_bind_states = w["inverse_bind_pose"]
    body_count = int(w["body_vertex_count"])
    mica_count = int(w["mica_vertex_count"])

    original_vertices = m["person4_original_vertices"].astype(np.float64)

scene = trimesh.load(GLB, force="scene")
main = scene.geometry["MHR_BODY_WITH_MICA_HEAD_STITCHED"]
vertices = np.asarray(main.vertices, dtype=np.float64)

assert vertices.shape == (23568, 3), vertices.shape
assert joints.shape == (23568, 8), joints.shape
assert skin_weights.shape == (23568, 8), skin_weights.shape
assert len(names) == 127 and len(parents) == 127
assert body_count == 18439 and mica_count == 5129
assert np.all(joints < 127)
assert np.all(np.isfinite(skin_weights))
assert np.allclose(skin_weights.sum(axis=1), 1.0, atol=1e-5)

# Verify the original MHR body coordinate conversion.
R = np.diag([1.0, -1.0, -1.0])
T = np.array([-0.05790154864113131,
              -0.8944844612772209,
              -2.4227278223645987])
converted = original_vertices @ R + T
body_error = np.linalg.norm(converted - vertices[:body_count], axis=1)

if body_error.max() > 1e-5:
    raise RuntimeError(
        f"Body coordinate validation failed: max error {body_error.max()}"
    )

# Recover global bind states from inverse-bind states.
global_states = np.stack([state_inverse(s) for s in inverse_bind_states])

# Validate the recovered hierarchy and local transforms.
local_states = np.zeros_like(global_states)
for i, parent in enumerate(parents):
    if parent < 0:
        local_states[i] = global_states[i]
    else:
        local_states[i] = state_compose(
            state_inverse(global_states[parent]),
            global_states[i]
        )

# Reconstruct globals from locals to check hierarchy consistency.
reconstructed = np.zeros_like(global_states)
for i, parent in enumerate(parents):
    reconstructed[i] = (
        local_states[i] if parent < 0
        else state_compose(reconstructed[parent], local_states[i])
    )

hierarchy_error = float(np.max(np.abs(reconstructed - global_states)))
if hierarchy_error > 1e-3:
    raise RuntimeError(f"Hierarchy reconstruction failed: {hierarchy_error}")

# Check each recovered inverse bind state against its global bind state.
ib_errors = []
for i in range(127):
    product = state_compose(global_states[i], inverse_bind_states[i])
    ib_errors.append(np.max(np.abs(product - np.array([0,0,0,0,0,0,1,1]))))

ib_error = float(max(ib_errors))
if ib_error > 1e-3:
    raise RuntimeError(f"Inverse-bind validation failed: {ib_error}")

report = {
    "status": "RIG_EXPORT_PREFLIGHT_PASSED",
    "main_mesh_vertices": len(vertices),
    "body_vertices": body_count,
    "mica_vertices": mica_count,
    "joint_count": len(names),
    "influences_per_vertex": joints.shape[1],
    "body_coordinate_max_error_m": float(body_error.max()),
    "hierarchy_reconstruction_error": hierarchy_error,
    "inverse_bind_identity_error": ib_error,
    "auxiliary_meshes": [
        name for name in scene.geometry
        if name != "MHR_BODY_WITH_MICA_HEAD_STITCHED"
    ],
    "exported": False
}

(OUT / "rig_v1_preflight_report.json").write_text(
    json.dumps(report, indent=2)
)
print(json.dumps(report, indent=2))

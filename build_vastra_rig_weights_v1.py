
#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree


ROOT = Path("/mnt/c/Users/karet/sam3d-project")

BASE = ROOT / "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

MHR_PATH = ROOT / "vastra-evaluation/vastra.npz"
MICA_PATH = BASE / "mica_head_surface_cut_candidate_v2.npz"
RIG_PATH = BASE / "person4_mhr_skinning.npz"

V2_PATH = BASE / "NECK_STITCH_V2/vastra_neck_stitched_v2.glb"

OUTPUT_NPZ = BASE / "NECK_STITCH_V2/vastra_rig_weights_v1.npz"
OUTPUT_REPORT = BASE / "NECK_STITCH_V2/vastra_rig_weights_v1_report.json"

BODY_COUNT = 18439
MICA_COUNT = 5129
K = 8

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

ALLOWED_JOINTS = [
    "c_spine2",
    "c_spine3",
    "c_neck",
    "c_neck_twist1_proc",
    "c_neck_twist0_proc",
    "c_head",
    "c_jaw",
    "l_clavicle",
    "r_clavicle",
]


def load_primary_mesh(path):
    scene = trimesh.load(path, force="scene")

    matches = [
        geometry
        for geometry in scene.geometry.values()
        if isinstance(geometry, trimesh.Trimesh)
        and len(geometry.vertices) == BODY_COUNT + MICA_COUNT
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one 23568-vertex primary mesh; found {len(matches)}"
        )

    return matches[0]


def convert_to_eight_influences(dense):
    count = len(dense)

    indices = np.zeros((count, 8), dtype=np.uint32)
    weights = np.zeros((count, 8), dtype=np.float32)

    top = np.argpartition(dense, -8, axis=1)[:, -8:]

    values = np.take_along_axis(dense, top, axis=1)

    order = np.argsort(values, axis=1)[:, ::-1]

    top = np.take_along_axis(top, order, axis=1)
    values = np.take_along_axis(values, order, axis=1)

    indices[:, :] = top
    weights[:, :] = values

    sums = weights.sum(axis=1, keepdims=True)

    if np.any(sums <= 0):
        raise RuntimeError("Found vertices without skin weights")

    weights /= sums

    return indices, weights


def main():

    print("VAStra AI - RIG WEIGHT TRANSFER V1")

    for path in [MHR_PATH, MICA_PATH, RIG_PATH, V2_PATH]:
        if not path.exists():
            raise FileNotFoundError(path)

    mhr = np.load(MHR_PATH)
    mica = np.load(MICA_PATH)
    rig = np.load(RIG_PATH)

    body_vertices = np.asarray(
        mhr["vertices"], dtype=np.float64
    )

    mica_vertices = (
        np.asarray(mica["vertices"], dtype=np.float64) @ R + T
    )

    if body_vertices.shape != (BODY_COUNT, 3):
        raise RuntimeError("Unexpected MHR vertex count")

    if mica_vertices.shape != (MICA_COUNT, 3):
        raise RuntimeError("Unexpected MICA vertex count")

    print("Loading V2 mesh...")

    primary = load_primary_mesh(V2_PATH)

    combined_vertices = np.asarray(
        primary.vertices, dtype=np.float64
    )

    body_error = np.max(
        np.linalg.norm(
            combined_vertices[:BODY_COUNT] - body_vertices,
            axis=1
        )
    )

    mica_error = np.max(
        np.linalg.norm(
            combined_vertices[BODY_COUNT:] - mica_vertices,
            axis=1
        )
    )

    print("Body coordinate error:", body_error)
    print("MICA coordinate error:", mica_error)

    if body_error > 1e-5 or mica_error > 1e-5:
        raise RuntimeError(
            "V2 vertex ordering or coordinate verification failed"
        )

    source_indices = np.asarray(
        rig["joint_indices"], dtype=np.uint32
    )

    source_weights = np.asarray(
        rig["skin_weights"], dtype=np.float32
    )

    joint_names = rig["joint_names"]

    name_to_id = {
        str(name): i
        for i, name in enumerate(joint_names)
    }

    allowed_ids = np.array([
        name_to_id[name]
        for name in ALLOWED_JOINTS
    ])

    print("Building source weight matrix...")

    body_dense = np.zeros(
        (BODY_COUNT, len(joint_names)),
        dtype=np.float64
    )

    rows = np.repeat(np.arange(BODY_COUNT), 8)

    np.add.at(
        body_dense,
        (
            rows,
            source_indices.reshape(-1).astype(np.int64)
        ),
        source_weights.reshape(-1)
    )

    restricted = body_dense[:, allowed_ids]

    totals = restricted.sum(axis=1, keepdims=True)

    valid = totals[:, 0] > 1e-8

    restricted[valid] /= totals[valid]

    print("Building spatial index...")

    tree = cKDTree(body_vertices)

    distances, neighbors = tree.query(
        mica_vertices,
        k=K,
        workers=-1
    )

    interpolation = 1.0 / np.maximum(
        distances, 1e-8
    ) ** 2

    interpolation /= interpolation.sum(
        axis=1, keepdims=True
    )

    mica_dense = np.zeros(
        (MICA_COUNT, len(allowed_ids)),
        dtype=np.float64
    )

    for k in range(K):
        mica_dense += (
            restricted[neighbors[:, k]]
            * interpolation[:, k, None]
        )

    empty = mica_dense.sum(axis=1) <= 1e-8

    head_local_id = np.where(
        allowed_ids == name_to_id["c_head"]
    )[0][0]

    mica_dense[empty, head_local_id] = 1.0

    mica_dense /= mica_dense.sum(
        axis=1, keepdims=True
    )

    full_dense = np.zeros(
        (MICA_COUNT, len(joint_names)),
        dtype=np.float64
    )

    full_dense[:, allowed_ids] = mica_dense

    print("Converting MICA weights...")

    mica_indices, mica_weights = (
        convert_to_eight_influences(full_dense)
    )

    combined_indices = np.vstack([
        source_indices,
        mica_indices
    ])

    combined_weights = np.vstack([
        source_weights,
        mica_weights
    ])

    # Verify original body weights were preserved.
    assert np.array_equal(
        combined_indices[:BODY_COUNT],
        source_indices
    )

    assert np.array_equal(
        combined_weights[:BODY_COUNT],
        source_weights
    )

    sums = combined_weights.sum(axis=1)

    if not np.all(np.isfinite(combined_weights)):
        raise RuntimeError("Non-finite skin weights")

    if np.max(np.abs(sums - 1.0)) > 0.002:
        raise RuntimeError("Weight normalization failed")

    print("Saving weight data...")

    np.savez_compressed(
        OUTPUT_NPZ,
        joint_indices=combined_indices,
        skin_weights=combined_weights,
        joint_names=joint_names,
        joint_parents=rig["joint_parents"],
        inverse_bind_pose=rig["inverse_bind_pose"],
        body_vertex_count=np.array(BODY_COUNT),
        mica_vertex_count=np.array(MICA_COUNT),
        transfer_allowed_joint_ids=allowed_ids,
        transfer_allowed_joint_names=np.array(ALLOWED_JOINTS),
        mica_nearest_mhr_distances=distances[:, 0]
    )

    report = {
        "status": "V1_WEIGHT_TRANSFER_VALIDATED",
        "body_vertices": BODY_COUNT,
        "mica_vertices": MICA_COUNT,
        "combined_vertices": BODY_COUNT + MICA_COUNT,
        "body_coordinate_error": float(body_error),
        "mica_coordinate_error": float(mica_error),
        "interpolation_neighbors": K,
        "allowed_joints": ALLOWED_JOINTS,
        "fallback_head_vertices": int(empty.sum()),
        "mica_nearest_distance_mm": {
            "mean": float(distances[:, 0].mean() * 1000),
            "p95": float(np.percentile(distances[:, 0], 95) * 1000),
            "max": float(distances[:, 0].max() * 1000)
        },
        "body_weights_preserved": True,
        "joint_count": len(joint_names),
        "influences_per_vertex": 8,
        "max_weight_sum_error": float(
            np.max(np.abs(sums - 1.0))
        ),
        "rigged_glb_exported": False
    }

    OUTPUT_REPORT.write_text(
        json.dumps(report, indent=2)
    )

    print("\nTRANSFER COMPLETE")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


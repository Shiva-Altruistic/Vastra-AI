#!/usr/bin/env python3
"""Export a separately skinned GLB from an enriched SAM 3D Body NPZ.

The mesh is bound in its captured reconstructed pose. The initial skinning
matrices therefore evaluate to identity; later runtime joint updates deform
the mesh relative to that captured pose. This is a rigged asset, not an
animation clip.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import trimesh
from pygltflib import (
    Accessor, Attributes, Buffer, BufferView, GLTF2, Mesh, Node, Primitive,
    Scene, Skin, ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER, FLOAT, SCALAR, VEC3,
    VEC4, MAT4, UNSIGNED_INT, UNSIGNED_SHORT,
)


def add_accessor(gltf, blob, array, component_type, kind, target=None,
                 bounds=False):
    array = np.ascontiguousarray(array)
    while len(blob) % 4:
        blob.extend(b"\0")
    offset = len(blob)
    raw = array.tobytes()
    blob.extend(raw)
    view_id = len(gltf.bufferViews)
    gltf.bufferViews.append(BufferView(
        buffer=0, byteOffset=offset, byteLength=len(raw), target=target
    ))
    accessor = Accessor(
        bufferView=view_id, byteOffset=0, componentType=component_type,
        count=int(array.shape[0]), type=kind
    )
    if bounds:
        accessor.min = np.min(array, axis=0).astype(float).tolist()
        accessor.max = np.max(array, axis=0).astype(float).tolist()
    accessor_id = len(gltf.accessors)
    gltf.accessors.append(accessor)
    return accessor_id


def get_buffer(buffers, suffix):
    found = [v for k, v in buffers.items() if k.endswith(suffix)]
    if len(found) != 1:
        raise RuntimeError(f"Expected one MHR buffer ending {suffix!r}; got {len(found)}")
    return found[0].detach().cpu().numpy()


def load_mhr(checkpoint):
    model = torch.jit.load(str(checkpoint), map_location="cpu")
    buffers = dict(model.named_buffers())
    return {
        "parents": get_buffer(buffers, "joint_parents").astype(np.int64),
        "vertex_ids": get_buffer(buffers, "vert_indices_flattened").astype(np.int64),
        "joint_ids": get_buffer(buffers, "skin_indices_flattened").astype(np.int64),
        "weights": get_buffer(buffers, "skin_weights_flattened").astype(np.float32),
    }


def make_influences(vertex_count, joint_count, vertex_ids, joint_ids, weights):
    if not (len(vertex_ids) == len(joint_ids) == len(weights)):
        raise ValueError("Flattened skinning arrays have inconsistent lengths.")
    if vertex_ids.min() < 0 or vertex_ids.max() >= vertex_count:
        raise ValueError("Skinning vertex index out of range.")
    if joint_ids.min() < 0 or joint_ids.max() >= joint_count:
        raise ValueError("Skinning joint index out of range.")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Skin weights must be finite and non-negative.")

    rows = [[] for _ in range(vertex_count)]
    for v, j, w in zip(vertex_ids, joint_ids, weights):
        if w > 0:
            rows[int(v)].append((int(j), float(w)))
    if any(not row for row in rows):
        raise ValueError("At least one mesh vertex has no positive skinning weights.")

    max_count = max(len(row) for row in rows)
    set_count = math.ceil(max_count / 4)
    joint_sets = [np.zeros((vertex_count, 4), np.uint16) for _ in range(set_count)]
    weight_sets = [np.zeros((vertex_count, 4), np.float32) for _ in range(set_count)]

    for vi, row in enumerate(rows):
        row.sort(key=lambda pair: pair[1], reverse=True)
        total = sum(w for _, w in row)
        if total <= 0:
            raise ValueError(f"Vertex {vi} has zero total skin weight.")
        for k, (joint, weight) in enumerate(row):
            set_id, slot = divmod(k, 4)
            joint_sets[set_id][vi, slot] = joint
            weight_sets[set_id][vi, slot] = weight / total
    return joint_sets, weight_sets, max_count


def matrix_column_major(matrix):
    return np.asarray(matrix, np.float32).T.reshape(-1).tolist()


def global_to_local(global_matrices, parents):
    local = np.zeros_like(global_matrices)
    for i, parent in enumerate(parents):
        local[i] = global_matrices[i] if parent == -1 else (
            np.linalg.inv(global_matrices[int(parent)]) @ global_matrices[i]
        )
    return local


def export(npz_path, checkpoint_path, output_path):
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"vertices", "faces", "camera_translation",
                    "pred_joint_coords", "pred_global_rots"}
        missing = sorted(required - set(data.files))
        if missing:
            raise RuntimeError(
                f"NPZ is missing {missing}. It predates the Stage 24.1 patch; "
                "a new reconstruction is required to create the enriched NPZ."
            )
        vertices = np.asarray(data["vertices"], np.float32)
        faces = np.asarray(data["faces"], np.uint32)
        cam_t = np.asarray(data["camera_translation"], np.float32).reshape(1, 3)
        joint_coords = np.asarray(data["pred_joint_coords"], np.float32)
        global_rots = np.asarray(data["pred_global_rots"], np.float32)

    mhr = load_mhr(checkpoint_path)
    parents = mhr["parents"]
    joint_count, vertex_count = len(parents), len(vertices)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Unexpected vertices shape: {vertices.shape}")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.max() >= vertex_count:
        raise ValueError("Invalid triangle face array.")
    if joint_coords.shape != (joint_count, 3):
        raise ValueError(f"Expected joint coords {(joint_count, 3)}, got {joint_coords.shape}")
    if global_rots.shape != (joint_count, 3, 3):
        raise ValueError(f"Expected global rotations {(joint_count, 3, 3)}, got {global_rots.shape}")
    if np.any(parents >= joint_count) or np.any(parents < -1):
        raise ValueError("Invalid MHR parent index.")
    roots = np.flatnonzero(parents == -1)
    if len(roots) != 1:
        raise ValueError(f"Expected one root joint; found {len(roots)}.")

    # Match the static GLB coordinate conversion. MHR joint coordinates are
    # transformed with the same camera translation and axis conversion.
    C = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    joint_positions = (joint_coords + cam_t) @ C
    joint_rotations = np.einsum("ij,njk,kl->nil", C, global_rots, C)

    global_mats = np.repeat(np.eye(4, dtype=np.float32)[None], joint_count, axis=0)
    global_mats[:, :3, :3] = joint_rotations
    global_mats[:, :3, 3] = joint_positions
    local_mats = global_to_local(global_mats, parents)
    inverse_bind = np.linalg.inv(global_mats).astype(np.float32)

    jsets, wsets, max_influences = make_influences(
        vertex_count, joint_count, mhr["vertex_ids"], mhr["joint_ids"], mhr["weights"]
    )
    normals = np.asarray(
        trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals,
        np.float32
    )

    gltf = GLTF2()
    gltf.asset.version = "2.0"
    gltf.asset.generator = "DrapeX MHR Rigged Exporter"
    blob = bytearray()

    pos_id = add_accessor(gltf, blob, vertices, FLOAT, VEC3, ARRAY_BUFFER, True)
    norm_id = add_accessor(gltf, blob, normals, FLOAT, VEC3, ARRAY_BUFFER)
    idx_id = add_accessor(gltf, blob, faces.reshape(-1), UNSIGNED_INT,
                          SCALAR, ELEMENT_ARRAY_BUFFER)
    ibm_id = add_accessor(
        gltf, blob, inverse_bind.transpose(0, 2, 1), FLOAT, MAT4
    )

    attrs = {"POSITION": pos_id, "NORMAL": norm_id}
    for set_id, (joints, weights) in enumerate(zip(jsets, wsets)):
        attrs[f"JOINTS_{set_id}"] = add_accessor(
            gltf, blob, joints, UNSIGNED_SHORT, VEC4, ARRAY_BUFFER
        )
        attrs[f"WEIGHTS_{set_id}"] = add_accessor(
            gltf, blob, weights, FLOAT, VEC4, ARRAY_BUFFER
        )

    gltf.meshes = [Mesh(primitives=[Primitive(
        attributes=Attributes(**attrs), indices=idx_id, mode=4
    )], name="DrapeX_MHR_Mesh")]

    mesh_node = Node(name="DrapeX_Avatar_Mesh", mesh=0, skin=0)
    joint_node_ids = [i + 1 for i in range(joint_count)]
    children = [[] for _ in range(joint_count)]
    for i, parent in enumerate(parents):
        if parent >= 0:
            children[int(parent)].append(joint_node_ids[i])

    joint_nodes = []
    for i in range(joint_count):
        joint_nodes.append(Node(
            name=f"MHR_Joint_{i:03d}",
            matrix=matrix_column_major(local_mats[i]),
            children=children[i] or None,
        ))
    gltf.nodes = [mesh_node] + joint_nodes
    gltf.skins = [Skin(
        name="DrapeX_MHR_Skin",
        inverseBindMatrices=ibm_id,
        skeleton=joint_node_ids[int(roots[0])],
        joints=joint_node_ids,
    )]
    gltf.scenes = [Scene(
        name="DrapeX_Scene",
        nodes=[0, joint_node_ids[int(roots[0])]]
    )]
    gltf.scene = 0
    gltf.buffers = [Buffer(byteLength=len(blob))]
    gltf.set_binary_blob(bytes(blob))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gltf.save_binary(str(output_path))

    # At the captured bind pose, each joint matrix multiplied by its inverse
    # bind matrix must be identity.
    bind_error = float(np.max(np.abs(
        global_mats @ inverse_bind - np.eye(4, dtype=np.float32)
    )))
    if bind_error > 1e-4:
        raise RuntimeError(f"Bind-pose identity check failed: {bind_error}")

    print(f"Rigged GLB: {output_path}")
    print(f"Vertices: {vertex_count}; triangles: {len(faces)}; joints: {joint_count}")
    print(f"Maximum influences per vertex: {max_influences}")
    print(f"JOINTS_n / WEIGHTS_n sets: {len(jsets)}")
    print(f"Bind-pose identity max error: {bind_error:.8g}")
    print(f"File size: {output_path.stat().st_size} bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.npz, args.checkpoint, args.output)


if __name__ == "__main__":
    main()

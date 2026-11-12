import numpy as np
import pandas as pd
import trimesh

from pathlib import Path
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

root = Path("vastra-evaluation/mica-output/person4_alignment")
out = root / "MICA_LAPLACIAN_DEFORMATION_V2"
out.mkdir(exist_ok=True)

source = trimesh.load(root / "mica_head_person4_fresh_aligned.obj",
                      force="mesh", process=False)
V = np.asarray(source.vertices)
F = np.asarray(source.faces)

boundary = np.load(
    root / "BOUNDARY_RECOVERY_V1/mica_lower_boundary_ordered_indices.npy"
)

# Geodesic distance from the lower-head boundary.
edges = np.unique(np.sort(np.vstack([
    F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
]), axis=1), axis=0)

lengths = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
r = np.r_[edges[:, 0], edges[:, 1]]
c = np.r_[edges[:, 1], edges[:, 0]]
w = np.r_[lengths, lengths]

G = coo_matrix((w, (r, c)), shape=(len(V), len(V))).tocsr()
D = dijkstra(G, directed=False, indices=boundary)
geo = np.min(D, axis=0) * 1000

def face_metrics(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    Vnew = np.asarray(mesh.vertices)

    old = V[F]
    new = Vnew[F]

    old_cross = np.cross(old[:, 1]-old[:, 0], old[:, 2]-old[:, 0])
    new_cross = np.cross(new[:, 1]-new[:, 0], new[:, 2]-new[:, 0])

    old_area = np.linalg.norm(old_cross, axis=1) / 2
    new_area = np.linalg.norm(new_cross, axis=1) / 2
    ratio = new_area / np.maximum(old_area, 1e-15)

    disp = np.linalg.norm(Vnew - V, axis=1) * 1000

    old_n = old_cross / np.maximum(
        np.linalg.norm(old_cross, axis=1)[:, None], 1e-15)
    new_n = new_cross / np.maximum(
        np.linalg.norm(new_cross, axis=1)[:, None], 1e-15)

    normal_dot = np.einsum("ij,ij->i", old_n, new_n)

    return Vnew, ratio, normal_dot, disp

v1_path = root / "MICA_LOWER_HEAD_DEFORMATION_V1/mica_lower_head_deformed_candidate.obj"
v2_path = out / "mica_lower_head_laplacian_v2_candidate.obj"

v1, ratio1, normal1, disp1 = face_metrics(v1_path)
v2, ratio2, normal2, disp2 = face_metrics(v2_path)

centroids = V[F].mean(axis=1)
face_geo = np.min(
    np.linalg.norm(
        centroids[:, None, :] - V[boundary][None, :, :],
        axis=2
    ), axis=1
) * 1000

# Use actual mesh geodesic distance of each face's vertices.
face_geo = np.min(geo[F], axis=1)

rows = []
for i, face in enumerate(F):
    rows.append({
        "face_id": i,
        "vertex_0": int(face[0]),
        "vertex_1": int(face[1]),
        "vertex_2": int(face[2]),
        "V1_area_ratio": ratio1[i],
        "V2_area_ratio": ratio2[i],
        "V1_normal_dot": normal1[i],
        "V2_normal_dot": normal2[i],
        "V1_max_vertex_displacement_mm": disp1[face].max(),
        "V2_max_vertex_displacement_mm": disp2[face].max(),
        "min_vertex_geodesic_distance_mm": face_geo[i],
        "V2_centroid_x": centroids[i, 0],
        "V2_centroid_y": centroids[i, 1],
        "V2_centroid_z": centroids[i, 2],
    })

df = pd.DataFrame(rows)
df["V2_area_change_percent"] = (df["V2_area_ratio"] - 1) * 100
df["V1_area_change_percent"] = (df["V1_area_ratio"] - 1) * 100

df.sort_values("V2_area_ratio", ascending=False).to_csv(
    out / "face_distortion_all.csv", index=False
)

hot = df[
    (df["V2_area_ratio"] > 1.25) |
    (df["V2_area_ratio"] < 0.75) |
    (df["V2_normal_dot"] < 0.95)
].sort_values("V2_area_ratio", ascending=False)

hot.to_csv(out / "face_distortion_hotspots.csv", index=False)

print("Total flagged faces:", len(hot))
print("\nTop 30 V2 distortion hotspots:")
print(hot.head(30).to_string(index=False))
print("\nSaved:")
print(out / "face_distortion_all.csv")
print(out / "face_distortion_hotspots.csv")

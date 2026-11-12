from pathlib import Path
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import trimesh

ROOT = Path("vastra-evaluation/mica-output/person4_alignment")
V2 = ROOT / "CONSTRAINED_SURFACE_PATHS_V2"
OUT = ROOT / "CONSTRAINED_SURFACE_PATHS_V4"
BOUNDARY = ROOT / "BOUNDARY_RECOVERY_V1"
OUT.mkdir(parents=True, exist_ok=True)

archive = np.load(V2 / "surface_paths_v2.npz", allow_pickle=False)
print("V2 keys:", archive.files)

def load_key(names):
    for name in names:
        if name in archive.files:
            print("Loaded:", name, archive[name].shape)
            return archive[name]
    raise KeyError(f"Missing expected key. Available keys: {archive.files}")

V = load_key(["refined_vertices", "vertices_refined", "subdivided_vertices"]).astype(float)
F = load_key(["refined_faces", "faces_refined", "subdivided_faces"]).astype(np.int64)
tri_ids = load_key(["anchor_triangle_ids", "anchor_face_ids", "anchor_tri_ids"]).astype(int)
anchors = archive["anchor_points"].astype(float)

N = len(anchors)
if N != 30 or tri_ids.shape != (N,):
    raise ValueError(f"Expected 30 anchors and 30 triangle IDs; got {N}, {tri_ids.shape}")

candidate = F[tri_ids]
if candidate.shape != (N, 3):
    raise ValueError(f"Unexpected candidate shape: {candidate.shape}")

def point_triangle_distance(p, tri):
    a, b, c = tri
    v0, v1, v2 = b-a, c-a, p-a
    d00, d01, d11 = np.dot(v0,v0), np.dot(v0,v1), np.dot(v1,v1)
    d20, d21 = np.dot(v2,v0), np.dot(v2,v1)
    den = d00*d11-d01*d01
    if abs(den) < 1e-15:
        return float("inf")
    v = (d11*d20-d01*d21)/den
    w = (d00*d21-d01*d20)/den
    u = 1-v-w
    return float(np.linalg.norm(p-(u*a+v*b+w*c)))

anchor_errors = np.array([
    point_triangle_distance(anchors[i], V[F[tri_ids[i]]])
    for i in range(N)
])
print("Maximum anchor/triangle error (mm):", anchor_errors.max()*1000)
if anchor_errors.max() > 0.0005:
    raise ValueError("Anchor/triangle mismatch exceeds 0.5 mm. Stopping.")

# Six ordered states per anchor: distinct entry and exit vertices.
states = []
for i in range(N):
    s = [(int(a), int(b)) for a in candidate[i] for b in candidate[i] if a != b]
    if len(s) != 6:
        raise ValueError(f"Anchor {i} does not have six valid states.")
    states.append(s)

# Build weighted undirected graph over refined MHR mesh edges.
edges = np.vstack([F[:, [0,1]], F[:, [1,2]], F[:, [2,0]]])
edges = np.unique(np.sort(edges, axis=1), axis=0)
lengths = np.linalg.norm(V[edges[:,0]]-V[edges[:,1]], axis=1)
rows = np.r_[edges[:,0], edges[:,1]]
cols = np.r_[edges[:,1], edges[:,0]]
weights = np.r_[lengths, lengths]
graph = coo_matrix((weights,(rows,cols)),shape=(len(V),len(V))).tocsr()

candidate_nodes = np.unique(candidate.ravel())
print("Refined mesh:", len(V), "vertices,", len(F), "faces")
print("Unique candidate vertices:", len(candidate_nodes))
print("Computing shortest paths between candidate vertices...")

dist, pred = dijkstra(
    graph, directed=False, indices=candidate_nodes, return_predecessors=True
)
row_of = {int(v): i for i,v in enumerate(candidate_nodes)}

def distance(a,b):
    return float(dist[row_of[int(a)],int(b)])

def recover_path(source,target):
    source,target = int(source),int(target)
    if source == target:
        return [source]
    predecessor = pred[row_of[source]]
    path = [target]
    cur = target
    while cur != source:
        cur = int(predecessor[cur])
        if cur < 0 or len(path) > len(V):
            raise RuntimeError(f"Path reconstruction failed: {source} -> {target}")
        path.append(cur)
    return path[::-1]

# Anchor-local attachment costs.
local = []
for i in range(N):
    local.append(np.array([
        np.linalg.norm(anchors[i]-V[e]) + np.linalg.norm(anchors[i]-V[x])
        for e,x in states[i]
    ]))

# Transition matrix includes next anchor's local attachment cost.
transitions = []
for i in range(N):
    j = (i+1)%N
    mat = np.empty((6,6))
    for a,(_,exit_i) in enumerate(states[i]):
        for b,(entry_j,_) in enumerate(states[j]):
            mat[a,b] = distance(exit_i,entry_j)+local[j][b]
    transitions.append(mat)

# Exact cyclic DP: try each of six possible states at anchor zero.
best_cost = float("inf")
best_states = None

for fixed in range(6):
    dp = np.full((N,6),np.inf)
    back = np.full((N,6),-1,dtype=int)
    dp[0,fixed] = local[0][fixed]

    for i in range(N-1):
        for nxt in range(6):
            values = dp[i]+transitions[i][:,nxt]
            previous = int(np.argmin(values))
            dp[i+1,nxt] = values[previous]
            back[i+1,nxt] = previous

    closure = np.array([
        distance(states[N-1][s][1],states[0][fixed][0])
        for s in range(6)
    ])
    final = dp[N-1]+closure
    last = int(np.argmin(final))
    cost = float(final[last])

    if cost < best_cost:
        chosen = np.full(N,-1,dtype=int)
        chosen[-1] = last
        for i in range(N-1,0,-1):
            chosen[i-1] = back[i,chosen[i]]
        if chosen[0] != fixed:
            raise RuntimeError("Cyclic DP backtracking error.")
        best_cost = cost
        best_states = chosen

entries = np.array([states[i][best_states[i]][0] for i in range(N)])
exits = np.array([states[i][best_states[i]][1] for i in range(N)])

if np.any(entries == exits):
    raise RuntimeError("Invalid same-vertex entry/exit selection.")

# Reconstruct closed route, retaining the original anchor order.
parts = []
for i in range(N):
    j = (i+1)%N
    mesh_path = recover_path(exits[i],entries[j])
    segment = np.vstack([
        anchors[i],
        V[exits[i]],
        V[np.asarray(mesh_path)],
        anchors[j]
    ])
    keep = np.ones(len(segment),dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(segment,axis=0),axis=1)>1e-10
    parts.append(segment[keep])

route = parts[0]
for part in parts[1:]:
    route = np.vstack([route,part[1:]])

lengths_route = np.linalg.norm(np.diff(route,axis=0),axis=1)
route_length = float(lengths_route.sum())
mica_perimeter = float(np.linalg.norm(
    np.diff(np.vstack([anchors,anchors[0]]),axis=0),axis=1
).sum())

# Repeated non-adjacent coordinates.
seen = {}
repeated_points = []
for i,p in enumerate(np.round(route,9)):
    key = tuple(p)
    if key in seen and i-seen[key]>1:
        repeated_points.append([seen[key],i])
    else:
        seen[key] = i

# Repeated undirected edges.
seen_edges = {}
repeated_edges = []
for i in range(len(route)-1):
    a,b = tuple(np.round(route[i],9)),tuple(np.round(route[i+1],9))
    key = tuple(sorted((a,b)))
    if key in seen_edges:
        repeated_edges.append([seen_edges[key],i])
    else:
        seen_edges[key] = i

# Turn-angle diagnostics.
vectors = np.diff(route,axis=0)
norms = np.linalg.norm(vectors,axis=1)
unit = vectors[norms>1e-10]/norms[norms>1e-10,None]
angles = [
    float(np.degrees(np.arccos(np.clip(np.dot(unit[i],unit[i+1]),-1,1))))
    for i in range(len(unit)-1)
]
max_turn = max(angles,default=0)

# Check all anchors appear in the route in original order.
anchor_indices = []
cursor = 0
for i,p in enumerate(anchors):
    matches = [
        k for k in range(cursor,len(route))
        if np.linalg.norm(route[k]-p)<1e-8
    ]
    if not matches:
        raise RuntimeError(f"Anchor {i} missing or out of order.")
    anchor_indices.append(matches[0])
    cursor = matches[0]+1

report = {
    "version": "V4_CYCLIC_JOINT_ANCHOR_TRANSITION_OPTIMIZATION",
    "status": "ROUTE_BUILT_REQUIRES_GEOMETRIC_REVIEW",
    "anchor_count": N,
    "refined_vertex_count": len(V),
    "refined_face_count": len(F),
    "max_anchor_triangle_error_mm": float(anchor_errors.max()*1000),
    "selected_entry_vertices": entries.tolist(),
    "selected_exit_vertices": exits.tolist(),
    "route_point_count": len(route),
    "route_length_mm": route_length*1000,
    "mica_perimeter_mm": mica_perimeter*1000,
    "route_to_mica_perimeter_ratio": route_length/mica_perimeter,
    "minimum_segment_length_mm": float(lengths_route.min()*1000),
    "maximum_segment_length_mm": float(lengths_route.max()*1000),
    "repeated_nonadjacent_coordinate_pairs": repeated_points,
    "repeated_undirected_edge_pairs": repeated_edges,
    "maximum_turn_degrees": max_turn,
    "turns_over_90_degrees": sum(a>90 for a in angles),
    "turns_over_135_degrees": sum(a>135 for a in angles),
    "anchor_route_indices": anchor_indices,
    "note": "A route candidate is not an anatomically validated seam. No mesh cutting or welding performed."
}

np.savez_compressed(
    OUT/"surface_paths_v4.npz",
    route_points=route.astype(np.float32),
    anchors=anchors.astype(np.float32),
    selected_entry_vertices=entries,
    selected_exit_vertices=exits,
    selected_state_indices=best_states,
    refined_vertices=V.astype(np.float32),
    refined_faces=F.astype(np.int32)
)

with open(OUT/"surface_path_v4_report.json","w") as f:
    json.dump(report,f,indent=2)

scene = trimesh.Scene()
body = trimesh.Trimesh(vertices=V,faces=F,process=False)
body.visual.face_colors = [180,180,190,100]
scene.add_geometry(body,node_name="Person4_refined_MHR_surface")

for i,(a,b) in enumerate(zip(route[:-1],route[1:])):
    vec = b-a
    length = np.linalg.norm(vec)
    if length < 1e-8:
        continue
    cylinder = trimesh.creation.cylinder(radius=0.0012,height=length,sections=6)
    transform = trimesh.geometry.align_vectors([0,0,1],vec/length)
    transform[:3,3] = (a+b)/2
    cylinder.apply_transform(transform)
    cylinder.visual.face_colors = [255,80,40,255]
    scene.add_geometry(cylinder,node_name=f"V4_route_{i:03d}")

scene.add_geometry(
    trimesh.points.PointCloud(anchors,colors=np.tile([30,220,80,255],(N,1))),
    node_name="Ordered_MICA_boundary_anchors"
)
scene.export(OUT/"surface_paths_v4_diagnostic.glb")

print("\n========== V4 RESULT ==========")
print("Output:",OUT)
print("Route length (mm):",round(route_length*1000,3))
print("MICA perimeter (mm):",round(mica_perimeter*1000,3))
print("Ratio:",round(route_length/mica_perimeter,4))
print("Route points:",len(route))
print("Repeated coordinates:",len(repeated_points))
print("Repeated edges:",len(repeated_edges))
print("Maximum turn:",round(max_turn,2))
print("Turns >90 degrees:",sum(a>90 for a in angles))
print("Turns >135 degrees:",sum(a>135 for a in angles))
print("Report:",OUT/"surface_path_v4_report.json")
print("GLB:",OUT/"surface_paths_v4_diagnostic.glb")
print("No mesh cutting, welding, or geometry modification performed.")

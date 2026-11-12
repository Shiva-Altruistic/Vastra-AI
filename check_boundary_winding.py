import numpy as np

ROOT = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

mhr = np.load("vastra-evaluation/vastra.npz")
mica = np.load(f"{ROOT}/mica_head_surface_cut_candidate_v2.npz")
seam = np.load(f"{ROOT}/ordered_seam_correspondence.npz")

mask = np.load(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
).astype(bool)

def directed_boundary(faces):
    directed = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(directed, axis=1)
    _, inv, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    return directed[counts[inv] == 1]

def directed_edge_map(faces):
    boundary = directed_boundary(faces)
    return {tuple(sorted(map(int, e))): tuple(map(int, e))
            for e in boundary}

body_faces = mhr["faces"][~mask]
body_ids = seam["mhr_boundary_vertex_ids"].astype(int)
body_map = directed_edge_map(body_faces)

print("MHR ordered boundary:")
print("  Edges:", len(body_ids))
print("  All boundary edges:", all(
    tuple(sorted((int(body_ids[i]),
                  int(body_ids[(i+1) % len(body_ids)]))))
    in body_map for i in range(len(body_ids))
))

mica_faces = mica["faces"]
mica_map = directed_edge_map(mica_faces)

# Get the two original 106-point boundary loops.
edges = np.vstack([
    mica_faces[:, [0, 1]],
    mica_faces[:, [1, 2]],
    mica_faces[:, [2, 0]]
])
undirected = np.sort(edges, axis=1)
_, inv, counts = np.unique(
    undirected, axis=0, return_inverse=True, return_counts=True
)
boundary = edges[counts[inv] == 1]

graph = {}
for a, b in boundary:
    graph.setdefault(int(a), set()).add(int(b))
    graph.setdefault(int(b), set()).add(int(a))

remaining = set(graph)
loops = []
while remaining:
    start = min(remaining)
    loop = [start]
    prev, cur = None, start
    while True:
        nxt = min(graph[cur] - ({prev} if prev is not None else set()))
        if nxt == start:
            break
        loop.append(nxt)
        prev, cur = cur, nxt
    loops.append(np.array(loop, dtype=int))
    remaining.difference_update(loop)

for cid, loop in enumerate(x for x in loops if len(x) == 106):
    print(f"\nMICA loop {cid}:")
    for reverse in (False, True):
        ids = loop[::-1] if reverse else loop
        edge_matches = 0
        same_direction = 0
        for i in range(len(ids)):
            a, b = int(ids[i]), int(ids[(i+1) % len(ids)])
            actual = mica_map.get(tuple(sorted((a, b))))
            if actual is not None:
                edge_matches += 1
                same_direction += int(actual == (a, b))
        print(
            f"  reverse={reverse}: "
            f"boundary edges={edge_matches}/106, "
            f"same as traversal={same_direction}/106"
        )

print("\nMHR directed boundary edges:")
print("  Sample:", list(body_map.values())[:5])

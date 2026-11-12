import numpy as np
from pathlib import Path

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

mhr = np.load("vastra-evaluation/vastra.npz")
mica = np.load(ROOT / "mica_head_surface_cut_candidate_v2.npz")
mask = np.load(
    "phase3_2/diagnostics/full_face_candidate/full_face_triangle_mask.npy"
).astype(bool)

R = np.diag([1.0, -1.0, -1.0])
T = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def directed_boundary(faces):
    directed = np.vstack([
        faces[:, [0, 1]],
        faces[:, [1, 2]],
        faces[:, [2, 0]]
    ])
    undirected = np.sort(directed, axis=1)
    _, inverse, counts = np.unique(
        undirected, axis=0, return_inverse=True, return_counts=True
    )
    boundary = directed[counts[inverse] == 1]

    outgoing = {}
    incoming = {}
    for a, b in boundary:
        outgoing.setdefault(int(a), []).append(int(b))
        incoming.setdefault(int(b), []).append(int(a))

    bad = [
        v for v in set(outgoing) | set(incoming)
        if len(outgoing.get(v, [])) != 1 or len(incoming.get(v, [])) != 1
    ]
    if bad:
        raise RuntimeError(
            f"Boundary is not directed simple loops; bad vertices: {bad[:10]}"
        )

    loops = []
    remaining = set(outgoing)

    while remaining:
        start = min(remaining)
        loop = [start]
        current = start

        while True:
            nxt = outgoing[current][0]
            if nxt == start:
                break
            if nxt in loop:
                raise RuntimeError("Repeated vertex during directed traversal")
            loop.append(nxt)
            current = nxt

        loops.append(np.asarray(loop, dtype=np.int64))
        remaining.difference_update(loop)

    return loops

def resample(points, n=256):
    closed = np.vstack([points, points[0]])
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.r_[0, np.cumsum(lengths)]
    targets = np.linspace(0, cumulative[-1], n, endpoint=False)
    return np.column_stack([
        np.interp(targets, cumulative, closed[:, k])
        for k in range(3)
    ])

def best_match(a, b, allow_reverse):
    best = None
    directions = [False, True] if allow_reverse else [False]

    for reverse in directions:
        candidate = b[::-1] if reverse else b
        for shift in range(len(candidate)):
            ordered = np.roll(candidate, shift)
            pa = resample(a)
            pb = resample(ordered)
            d = np.linalg.norm(pa - pb, axis=1)
            score = float(d.mean())
            if best is None or score < best["mean"]:
                best = {
                    "mean": score,
                    "p95": float(np.percentile(d, 95)),
                    "max": float(d.max()),
                    "reverse": reverse,
                    "shift": shift,
                    "ordered_ids": ordered
                }
    return best

body_faces = mhr["faces"][~mask]
mica_faces = mica["faces"]

body_loops = directed_boundary(body_faces)
mica_loops = directed_boundary(mica_faces)

body_ids = np.load(ROOT / "ordered_seam_correspondence.npz")[
    "mhr_boundary_vertex_ids"
]
body = next(x for x in body_loops if set(x) == set(body_ids))

mica_candidates = [
    x for x in mica_loops if len(x) == 106
]
if len(mica_candidates) != 2:
    raise RuntimeError(
        f"Expected two directed 106-point MICA loops; got "
        f"{[len(x) for x in mica_candidates]}"
    )

mica_vertices = mica["vertices"] @ R + T
body_vertices = mhr["vertices"]

print("MHR directed neck loop:", len(body))
print("MICA directed neck loops:", [len(x) for x in mica_candidates])

for i, loop in enumerate(mica_candidates):
    same = best_match(body_vertices[body], mica_vertices[loop], False)
    either = best_match(body_vertices[body], mica_vertices[loop], True)

    print(f"\nMICA loop {i}:")
    print("  Same-direction alignment:")
    print(f"    mean={same['mean']*1000:.2f} mm")
    print(f"    p95 ={same['p95']*1000:.2f} mm")
    print(f"    max ={same['max']*1000:.2f} mm")
    print("  Best either-direction alignment:")
    print(f"    mean={either['mean']*1000:.2f} mm")
    print(f"    p95 ={either['p95']*1000:.2f} mm")
    print(f"    max ={either['max']*1000:.2f} mm")
    print(f"    reversed={either['reverse']}, shift={either['shift']}")

print("\nNo source mesh was modified.")

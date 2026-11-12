import numpy as np
from collections import defaultdict
from pathlib import Path

root = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1/MICA_SURFACE_RECOVERY_V1")
data = np.load(root / "original_mica_reconstructed.npz")
V, F = data["vertices"], data["faces"]
boundary = np.load(root / "original_boundary_edges.npy")

adj = defaultdict(set)
for a, b in boundary:
    adj[int(a)].add(int(b))
    adj[int(b)].add(int(a))

remaining = set(adj)
loops = []

while remaining:
    start = min(remaining)
    loop = [start]
    remaining.remove(start)
    previous, current = None, start

    while True:
        candidates = sorted(v for v in adj[current] if v != previous)
        nxt = next((v for v in candidates if v == start or v in remaining), None)

        if nxt is None or nxt == start:
            break

        loop.append(nxt)
        remaining.remove(nxt)
        previous, current = current, nxt

    loops.append(loop)

colors = np.tile([175, 175, 175], (len(V), 1)).astype(np.uint8)
loop_colors = [[255, 55, 55], [40, 130, 255]]

for i, loop in enumerate(loops):
    colors[loop] = loop_colors[i]

ply = root / "original_mica_boundaries_colored.ply"
with open(ply, "w") as f:
    f.write("ply\nformat ascii 1.0\n")
    f.write(f"element vertex {len(V)}\n")
    f.write("property float x\nproperty float y\nproperty float z\n")
    f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
    f.write(f"element face {len(F)}\n")
    f.write("property list uchar int vertex_indices\nend_header\n")

    for p, c in zip(V, colors):
        f.write(f"{p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]}\n")

    for tri in F:
        f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")

for i, loop in enumerate(loops):
    np.savetxt(
        root / f"boundary_group_{i}_ordered.csv",
        V[loop],
        delimiter=",",
        header="x,y,z",
        comments=""
    )
    print(f"Group {i}: {len(loop)} ordered vertices")

print("Exported:", ply)
print("Red = boundary group 0; blue = boundary group 1")

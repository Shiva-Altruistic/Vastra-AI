import numpy as np
import trimesh
from collections import defaultdict
from pathlib import Path

path = Path(
    "vastra-evaluation/mica-output/MICA_INTEGRATION_V1/"
    "NECK_STITCH_V2/vastra_neck_stitched_v2.obj"
)

mesh = trimesh.load(path, process=False, force="mesh")
faces = np.asarray(mesh.faces, dtype=np.int64)

BODY_END = 30748
MICA_END = BODY_END + 4222

def category(face_id):
    if face_id < BODY_END:
        return "MHR"
    if face_id < MICA_END:
        return "MICA"
    return "BRIDGE"

edge_owners = defaultdict(list)

for fi, face in enumerate(faces):
    for a, b in (
        (face[0], face[1]),
        (face[1], face[2]),
        (face[2], face[0])
    ):
        key = tuple(sorted((int(a), int(b))))
        edge_owners[key].append((fi, int(a), int(b)))

same_direction = []
overused = []

for edge, owners in edge_owners.items():
    if len(owners) > 2:
        overused.append((edge, owners))
    elif len(owners) == 2:
        f1, a1, b1 = owners[0]
        f2, a2, b2 = owners[1]
        if (a1, b1) == (a2, b2):
            same_direction.append((edge, owners))

print("V2 winding diagnostic")
print("Faces:", len(faces))
print("Winding-consistent:", mesh.is_winding_consistent)
print("Edges with same direction:", len(same_direction))
print("Edges with more than two faces:", len(overused))

categories = defaultdict(int)

for edge, owners in same_direction:
    pair = tuple(sorted(category(x[0]) for x in owners))
    categories[pair] += 1

print("\nSame-direction edge categories:")
for pair, count in sorted(categories.items()):
    print(f"  {pair}: {count}")

print("\nFirst 20 problematic edges:")
for edge, owners in same_direction[:20]:
    print(
        "  Edge:", edge,
        "Faces:",
        [(x[0], category(x[0]), (x[1], x[2])) for x in owners]
    )

print("\nFirst 10 overused edges:")
for edge, owners in overused[:10]:
    print("  Edge:", edge, "Face IDs:", [x[0] for x in owners])

print("\nNo files modified.")

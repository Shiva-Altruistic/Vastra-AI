from pathlib import Path
import json
import numpy as np

ROOT = Path("vastra-evaluation/mica-output/person4_alignment/CONSTRAINED_SURFACE_PATHS_V4")

data = np.load(ROOT / "surface_paths_v4.npz")
route = data["route_points"].astype(float)
anchors = data["anchors"].astype(float)
entries = data["selected_entry_vertices"]
exits = data["selected_exit_vertices"]
V = data["refined_vertices"].astype(float)

report = json.loads((ROOT / "v4_integrity_diagnostic.json").read_text())
contacts = report["near_contacts"]
anchor_indices = report["anchor_route_indices"]

segment_lengths = np.linalg.norm(np.diff(route, axis=0), axis=1) * 1000

def nearest_anchor(point):
    distances = np.linalg.norm(anchors - point, axis=1)
    i = int(np.argmin(distances))
    return i, float(distances[i] * 1000)

print("=" * 75)
print("V4 LOCAL CONTACT INVESTIGATION")
print("=" * 75)

for number, item in enumerate(sorted(contacts, key=lambda x: x["distance_mm"]), 1):
    i = item["segment_a"]
    j = item["segment_b"]

    print(f"\nCONTACT {number}: segments {i} and {j}")
    print(f"Minimum distance: {item['distance_mm']:.4f} mm")

    for s in sorted(set([i-1, i, i+1, j-1, j, j+1])):
        if s < 0 or s >= len(segment_lengths):
            continue

        a = route[s]
        b = route[s+1]
        ai, ad = nearest_anchor(a)
        bi, bd = nearest_anchor(b)

        print(
            f"  Segment {s:3d}: length={segment_lengths[s]:8.3f} mm | "
            f"nearest anchors={ai} ({ad:.2f}mm), {bi} ({bd:.2f}mm)"
        )

    print("  Contact segment endpoints:")
    for s in [i, j]:
        print(f"    Segment {s}:")
        print("      start:", np.round(route[s], 7).tolist())
        print("      end:  ", np.round(route[s+1], 7).tolist())

    print("  Local route points:")
    for k in range(max(0, i-1), min(len(route), j+3)):
        ai, ad = nearest_anchor(route[k])
        print(
            f"    route[{k:3d}] = {np.round(route[k], 7).tolist()} "
            f"| nearest anchor {ai}, {ad:.2f} mm"
        )

print("\n" + "=" * 75)
print("ANCHOR ATTACHMENT SUMMARY")
print("=" * 75)

for i in range(len(anchors)):
    print(
        f"Anchor {i:02d} | route index {anchor_indices[i]:3d} | "
        f"entry vertex {int(entries[i]):5d} | "
        f"exit vertex {int(exits[i]):5d} | "
        f"entry-exit distance "
        f"{np.linalg.norm(V[entries[i]]-V[exits[i]])*1000:.3f} mm"
    )

print("\nInvestigation complete. No geometry was modified.")

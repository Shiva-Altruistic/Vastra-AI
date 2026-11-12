import numpy as np
import igl
from scipy.spatial import cKDTree

P = "vastra-evaluation/mica-output/MICA_INTEGRATION_V1"

C = np.load(f"{P}/mica_head_surface_cut_candidate_v2.npz")
S = np.load(f"{P}/ordered_seam_correspondence.npz")

V = C["vertices"]
F = C["faces"].astype(np.int32)
I = C["index_map"]

loops = igl.boundary_loop_all(F)
mica_loop = np.asarray(loops[1], dtype=int)
mica_points = V[mica_loop]

mhr_points = np.asarray(S["mhr_boundary_points"], dtype=float)

def resample_closed(points, count):
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.linspace(0, cumulative[-1], count, endpoint=False)

    result = []
    for t in targets:
        i = min(np.searchsorted(cumulative, t, side="right") - 1,
                len(lengths) - 1)
        alpha = (t - cumulative[i]) / max(lengths[i], 1e-15)
        result.append(closed[i] * (1-alpha) + closed[i+1] * alpha)

    return np.asarray(result), float(cumulative[-1])

N = 512
mica_sample, mica_length = resample_closed(mica_points, N)
mhr_sample, mhr_length = resample_closed(mhr_points, N)

best = None
for reverse in (False, True):
    candidate = mhr_sample[::-1] if reverse else mhr_sample

    for shift in range(N):
        aligned = np.roll(candidate, shift, axis=0)
        distances = np.linalg.norm(mica_sample - aligned, axis=1)
        score = np.mean(distances ** 2)

        if best is None or score < best[0]:
            best = (score, reverse, shift, distances)

score, reverse, shift, distances = best

print("MICA head seam vertices:", len(mica_points))
print("MHR neck seam vertices:", len(mhr_points))
print("MICA perimeter:", mica_length)
print("MHR perimeter:", mhr_length)
print("Perimeter ratio MICA/MHR:", mica_length / mhr_length)
print("Best orientation reversed:", reverse)
print("Best cyclic offset:", shift)
print("Resampled distance mean:", float(distances.mean()))
print("Resampled distance P95:", float(np.percentile(distances, 95)))
print("Resampled distance max:", float(distances.max()))

tree = cKDTree(mhr_points)
d, _ = tree.query(mica_points)
print("\nDirect nearest-boundary distances:")
print("Mean:", float(d.mean()))
print("P95:", float(np.percentile(d, 95)))
print("Max:", float(d.max()))

np.savez_compressed(
    f"{P}/neck_seam_comparison.npz",
    mica_loop_vertex_ids=mica_loop,
    mica_loop_points=mica_points,
    mhr_boundary_points=mhr_points,
    best_reverse=np.asarray(reverse),
    best_shift=np.asarray(shift),
    resampled_mean=np.asarray(distances.mean()),
    resampled_p95=np.asarray(np.percentile(distances, 95)),
    resampled_max=np.asarray(distances.max())
)
print("\nSaved neck_seam_comparison.npz")

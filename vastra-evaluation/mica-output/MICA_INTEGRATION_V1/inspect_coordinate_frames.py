import numpy as np
from pathlib import Path

ROOT = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")
REC = ROOT / "MICA_SURFACE_RECOVERY_V1"

mica = np.load(REC / "original_mica_reconstructed.npz")
mhr = np.load(ROOT / "person4_mhr_skinning.npz")

def report(name, points):
    points = np.asarray(points, dtype=np.float64)
    print(f"\n{name}")
    print("Shape:", points.shape)
    print("Min:", np.round(points.min(axis=0), 6))
    print("Max:", np.round(points.max(axis=0), 6))
    print("Centroid:", np.round(points.mean(axis=0), 6))
    print("Extent:", np.round(points.max(axis=0) - points.min(axis=0), 6))

report("MICA original vertices", mica["vertices"])
report("MICA blue boundary", np.loadtxt(
    REC / "boundary_group_1_ordered.csv",
    delimiter=",", skiprows=1
))
report("MHR rest_vertices", mhr["rest_vertices"])
report("MHR person4_original_vertices", mhr["person4_original_vertices"])

print("\n=== EXISTING TRANSFORM / ALIGNMENT FILES ===")
for path in sorted(ROOT.rglob("*")):
    if path.is_file() and (
        any(word in path.name.lower() for word in
            ["transform", "alignment", "coordinate", "registration", "landmark"])
        and path.suffix.lower() in [".npz", ".json", ".npy", ".txt", ".csv"]
    ):
        print(path.relative_to(ROOT))
        if path.suffix == ".npz":
            try:
                d = np.load(path, allow_pickle=False)
                for k in d.files:
                    a = d[k]
                    if a.size <= 36 and np.issubdtype(a.dtype, np.number):
                        print(" ", k, "=", a)
                    else:
                        print(" ", k, "shape=", a.shape)
            except Exception as e:
                print("  Could not inspect:", e)

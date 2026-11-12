import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path("vastra-evaluation")
OUT = ROOT / "mica-output/MICA_INTEGRATION_V1"

# --------------------------------------------------
# 1. Load original SAM-3D body
# --------------------------------------------------

data = np.load(ROOT / "vastra.npz")

native_vertices = data["original_vertices"].astype(np.float64)
all_faces = data["faces"].astype(np.int64)

mask_path = Path(
    "phase3_2/diagnostics/full_face_candidate/"
    "full_face_triangle_mask.npy"
)

face_mask = np.load(mask_path).astype(bool)

if len(face_mask) != len(all_faces):
    raise RuntimeError("Facial triangle mask does not match MHR topology.")

# --------------------------------------------------
# 2. Apply verified coordinate transformation
# --------------------------------------------------

R = np.diag([1.0, -1.0, -1.0])

translation = np.array([
    -0.05790154864113131,
    -0.8944844612772209,
    -2.4227278223645987
])

def transform(points):
    return np.asarray(points) @ R + translation

mhr_vertices = transform(native_vertices)

# --------------------------------------------------
# 3. Extract selected MHR facial region
# --------------------------------------------------

mhr_faces = all_faces[face_mask]

if len(mhr_faces) == 0:
    raise RuntimeError("Selected MHR facial region is empty.")

mhr_face = trimesh.Trimesh(
    vertices=mhr_vertices.copy(),
    faces=mhr_faces.copy(),
    process=False
)

# --------------------------------------------------
# 4. Load aligned MICA face
# --------------------------------------------------

mica_path = OUT / "mica_head_person4_aligned.obj"

if not mica_path.exists():
    raise FileNotFoundError(mica_path)

mica_source = trimesh.load(
    mica_path,
    force="mesh",
    process=False
)

mica_vertices = transform(
    np.asarray(mica_source.vertices)
)

mica_faces = np.asarray(mica_source.faces).copy()

mica = trimesh.Trimesh(
    vertices=mica_vertices.copy(),
    faces=mica_faces,
    process=False
)

if len(mica.faces) == 0:
    raise RuntimeError("MICA mesh is empty.")

# --------------------------------------------------
# 5. Sample both surfaces
# --------------------------------------------------

np.random.seed(42)

SAMPLE_COUNT = 30000

mhr_samples, _ = trimesh.sample.sample_surface(
    mhr_face,
    SAMPLE_COUNT
)

mica_samples, _ = trimesh.sample.sample_surface(
    mica,
    SAMPLE_COUNT
)

# --------------------------------------------------
# 6. Bidirectional nearest-surface distances
# --------------------------------------------------

mhr_tree = cKDTree(mhr_samples)
mica_tree = cKDTree(mica_samples)

mica_to_mhr, _ = mhr_tree.query(
    mica_samples,
    k=1
)

mhr_to_mica, _ = mica_tree.query(
    mhr_samples,
    k=1
)

def calculate_stats(values):
    return {
        "mean_mm": float(np.mean(values) * 1000),
        "median_mm": float(np.median(values) * 1000),
        "p95_mm": float(np.percentile(values, 95) * 1000),
        "p99_mm": float(np.percentile(values, 99) * 1000),
        "max_mm": float(np.max(values) * 1000),
        "within_5mm_percent": float(
            np.mean(values <= 0.005) * 100
        ),
        "within_10mm_percent": float(
            np.mean(values <= 0.010) * 100
        ),
        "within_20mm_percent": float(
            np.mean(values <= 0.020) * 100
        )
    }

# --------------------------------------------------
# 7. Generate report
# --------------------------------------------------

report = {
    "status": "FULL_FACE_SURFACE_ALIGNMENT_DIAGNOSTIC",
    "read_only": True,
    "sample_count_per_surface": SAMPLE_COUNT,

    "mhr_selected_region": {
        "vertices": int(len(np.unique(mhr_faces))),
        "faces": int(len(mhr_faces)),
        "bounds": mhr_face.bounds.tolist()
    },

    "mica": {
        "vertices": int(len(mica.vertices)),
        "faces": int(len(mica.faces)),
        "connected_components": int(
            len(mica.split(only_watertight=False))
        ),
        "bounds": mica.bounds.tolist()
    },

    "mica_to_mhr": calculate_stats(mica_to_mhr),

    "mhr_to_mica": calculate_stats(mhr_to_mica),

    "combined_symmetric_mean_mm": float(
        (
            mica_to_mhr.mean() +
            mhr_to_mica.mean()
        ) * 500
    ),

    "warning": (
        "Nearest-surface distances are approximate sampled diagnostics. "
        "They do not prove facial identity, anatomical correspondence, "
        "absence of intersections, or valid stitching."
    )
}

report_path = OUT / "full_face_alignment_report.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\n========== FULL FACE ALIGNMENT REPORT ==========")
print(json.dumps(report, indent=2))

print("\n========== OUTPUT ==========")
print("Python file:", OUT / "validate_full_face_alignment.py")
print("JSON report:", report_path)
print("\nNo original geometry was modified.")

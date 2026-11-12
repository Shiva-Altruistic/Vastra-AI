import json
from pathlib import Path
import numpy as np

BASE = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

print("\n========== EXISTING INTEGRATION ALGORITHMS ==========")

scripts = [
    "build_candidate_v3.py",
    "build_v31_seam.py",
    "build_v31_triangle_path.py",
    "build_surface_seam_path.py",
    "compare_natural_mica_mhr_seam.py",
    "validate_v3.py",
]

for name in scripts:
    path = BASE / name
    print(f"\n{'=' * 20} {name} {'=' * 20}")
    if path.exists():
        print(path.read_text(errors="replace"))
    else:
        print("NOT FOUND")

print("\n========== EXISTING MAPPING ARRAYS ==========")

archives = [
    BASE / "ordered_seam_correspondence.npz",
    BASE / "natural_mica_mhr_seam_diagnostic.npz",
    BASE / "neck_seam_comparison.npz",
    BASE / "person4_mhr_skinning.npz",
    BASE / "mica_head_surface_cut_candidate_v2.npz",
]

for path in archives:
    print(f"\n--- {path.name} ---")
    if not path.exists():
        print("NOT FOUND")
        continue

    try:
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                arr = archive[key]
                print(
                    f"{key}: shape={arr.shape}, "
                    f"dtype={arr.dtype}"
                )
                if arr.size <= 20:
                    print("  values:", arr.tolist())
    except Exception as exc:
        print("READ ERROR:", repr(exc))

print("\n========== EXISTING REPORTS ==========")

reports = [
    "candidate_v3_report.json",
    "seam_correspondence_report.json",
    "seam_measurement_report.json",
    "seam_normal_report.json",
    "integration_analysis.json",
    "coordinate_transform_report.json",
    "mica_person4_alignment_report.json",
]

for name in reports:
    path = BASE / name
    print(f"\n--- {name} ---")
    if path.exists():
        try:
            print(json.dumps(json.loads(path.read_text()), indent=2))
        except Exception as exc:
            print("READ ERROR:", repr(exc))
    else:
        print("NOT FOUND")

print("\n========== AUDIT COMPLETE ==========")
print("No geometry or original asset was modified.")

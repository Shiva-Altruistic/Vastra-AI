from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.io.sam3d_adapter import load_sam3d_output

NPZ = Path("../outputs/person_person_0.npz")
if not NPZ.exists():
    NPZ = Path("outputs/person_person_0.npz")

if not NPZ.exists():
    raise FileNotFoundError("Could not locate outputs/person_person_0.npz")

data = load_sam3d_output(NPZ)
kp = data.aligned_keypoints

PAIRS = {
    "shoulders": (5, 6),
    "hips": (9, 10),
    "knees": (11, 12),
    "ankles": (13, 14),
}

print("=" * 68)
print("BILATERAL BODY SYMMETRY DIAGNOSTICS")
print("=" * 68)

print("\nCoordinate convention:")
print("X = left/right, Y = vertical, Z = front/back")
print("All distances below are still in model units or scaled estimates.")

for name, (left_idx, right_idx) in PAIRS.items():
    left = kp[left_idx]
    right = kp[right_idx]

    separation = np.linalg.norm(left - right)
    vertical_difference = abs(left[1] - right[1])
    depth_difference = abs(left[2] - right[2])
    horizontal_difference = abs(left[0] - right[0])

    print(f"\n{name.upper()}")
    print(f"  Left landmark:       {left}")
    print(f"  Right landmark:      {right}")
    print(f"  3D separation:       {separation:.5f}")
    print(f"  Vertical difference: {vertical_difference:.5f}")
    print(f"  X difference:        {horizontal_difference:.5f}")
    print(f"  Depth difference:    {depth_difference:.5f}")

print("\n" + "=" * 68)
print("POSE QUALITY FLAGS")
print("=" * 68)

shoulder_dy = abs(kp[5, 1] - kp[6, 1])
hip_dy = abs(kp[9, 1] - kp[10, 1])
knee_dy = abs(kp[11, 1] - kp[12, 1])
ankle_dy = abs(kp[13, 1] - kp[14, 1])

checks = {
    "Shoulder vertical difference": shoulder_dy,
    "Hip vertical difference": hip_dy,
    "Knee vertical difference": knee_dy,
    "Ankle vertical difference": ankle_dy,
}

for label, value in checks.items():
    status = "CHECK" if value > 0.05 else "OK"
    print(f"{label:32s}: {value:.5f}  [{status}]")

print("\nIMPORTANT:")
print("- Symmetry is a diagnostic, not a requirement for every human pose.")
print("- Natural posture and camera perspective can create asymmetry.")
print("- These checks cannot establish measurement accuracy.")
print("\nSYMMETRY DIAGNOSTICS COMPLETE")

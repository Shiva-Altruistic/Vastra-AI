import numpy as np
from pathlib import Path

root = Path("vastra-evaluation/mica-output/MICA_INTEGRATION_V1")

print("=== AVAILABLE MICA / MHR DATA ===")

for path in sorted(root.rglob("*.npz")):
    try:
        data = np.load(path, allow_pickle=False)
        print(f"\nFILE: {path}")
        for key in data.files:
            value = data[key]
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
    except Exception as e:
        print(f"\nCould not inspect {path}: {e}")

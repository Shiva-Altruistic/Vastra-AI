
import numpy as np
from pathlib import Path

npz_path = Path("outputs/person_person_0.npz")

print("=" * 60)
print("SAM 3D - NPZ INSPECTION")
print("=" * 60)

if not npz_path.exists():
    raise FileNotFoundError(npz_path)

data = np.load(npz_path, allow_pickle=False)

print("\nAvailable keys:")
print(data.files)

for key in data.files:
    arr = data[key]

    print("\n" + "-" * 50)
    print("KEY:", key)
    print("Shape:", arr.shape)
    print("Data type:", arr.dtype)

    if np.issubdtype(arr.dtype, np.number):
        print("Minimum:", np.nanmin(arr))
        print("Maximum:", np.nanmax(arr))
        print("Mean:", np.nanmean(arr))
    else:
        print("Non-numeric data")

print("\nNPZ INSPECTION COMPLETED")

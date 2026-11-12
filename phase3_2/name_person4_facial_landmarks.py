import ast
import csv
import re
import urllib.request
import numpy as np
from pathlib import Path

ROOT = Path.cwd()
OUT = ROOT / "vastra-evaluation/mica-output/person4_alignment"

URL = (
    "https://raw.githubusercontent.com/facebookresearch/sapiens2/"
    "main/sapiens/pose/configs/_base_/keypoints308.py"
)

print("Fetching official Sapiens keypoint definitions...")
source = urllib.request.urlopen(URL, timeout=30).read().decode("utf-8")

# Extract keypoint_info dictionary entries without evaluating dataset_info.
pattern = re.compile(
    r"['\"]?(\d+)['\"]?\s*:\s*dict\s*\(\s*"
    r"name\s*=\s*['\"]([^'\"]+)['\"]",
    re.MULTILINE
)

names = {int(index): name for index, name in pattern.findall(source)}

if not names:
    raise RuntimeError(
        "No keypoint names extracted. Configuration syntax may differ."
    )

coords = np.load(OUT / "person4_238_facial_keypoints.npy")

if len(coords) != 238:
    raise RuntimeError(f"Expected 238 coordinates, got {len(coords)}")

rows = []
missing = []

for i, xyz in enumerate(coords):
    global_idx = i + 70
    name = names.get(global_idx)

    if name is None:
        missing.append(global_idx)
        continue

    rows.append([i, global_idx, name, *xyz.tolist()])

if missing:
    raise RuntimeError(f"Missing keypoint names for indices: {missing}")

path = OUT / "person4_named_facial_landmarks.csv"

with path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "local_index", "sapiens_index", "landmark_name", "x", "y", "z"
    ])
    writer.writerows(rows)

print("Total Sapiens names parsed:", len(names))
print("Person 4 facial landmarks named:", len(rows))

print("\nFirst 20:")
for row in rows[:20]:
    print(
        f"{row[1]:3d}  {row[2]:42s} "
        f"{row[3]: .5f} {row[4]: .5f} {row[5]: .5f}"
    )

print("\nLast 10:")
for row in rows[-10:]:
    print(row[1], row[2])

print("\nSaved:", path)

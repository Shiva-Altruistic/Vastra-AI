from pathlib import Path
import csv
import numpy as np

path = Path(
    "vastra-evaluation/mica-output/person4_alignment/"
    "MICA_MHR_BOUNDARY_V7/boundary_displacement_v7.csv"
)

with open(path, newline="") as f:
    rows = list(csv.DictReader(f))

rows.sort(key=lambda r: int(r["boundary_order"]))

print("\nBOUNDARY DISPLACEMENT — ORDERED AROUND LOOP")
print("-" * 115)
print(
    f"{'ID':>3} {'Distance':>10} {'DX':>10} {'DY':>10} "
    f"{'DZ':>10} {'Normal dot':>12} {'Class':>12} {'MHR face':>10}"
)

vectors = []
for r in rows:
    dx = float(r["dx_mm"])
    dy = float(r["dy_mm"])
    dz = float(r["dz_mm"])
    d = float(r["distance_mm"])
    vectors.append([dx,dy,dz])

    print(
        f"{int(r['boundary_order']):3d} "
        f"{d:10.3f} {dx:10.3f} {dy:10.3f} {dz:10.3f} "
        f"{float(r['normal_dot']):12.4f} "
        f"{r['classification']:>12} "
        f"{int(r['mhr_closest_face_id']):10d}"
    )

vectors = np.asarray(vectors)
mean_vector = vectors.mean(axis=0)
residuals = vectors - mean_vector

print("\nDISPLACEMENT PATTERN")
print("Mean displacement vector (mm):", np.round(mean_vector,3))
print("Mean vector magnitude (mm):", round(np.linalg.norm(mean_vector),3))
print("Mean residual magnitude (mm):", round(np.linalg.norm(residuals,axis=1).mean(),3))
print("Maximum residual magnitude (mm):", round(np.linalg.norm(residuals,axis=1).max(),3))

print("\nInterpretation guide:")
print("- Similar vectors around the loop: possible systematic alignment offset.")
print("- Vectors changing smoothly around the loop: possible shape/scale mismatch.")
print("- Abruptly changing vectors: local geometry or correspondence problem.")
print("- Do not modify either mesh based on this diagnostic alone.")

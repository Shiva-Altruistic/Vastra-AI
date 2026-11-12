from pathlib import Path
import numpy as np

BASE = Path("body-measurement-engine")
if not BASE.exists():
    BASE = Path(".")

geometry_file = BASE / "outputs/body_aligned_geometry.npz"
contour_file = BASE / "inspection/selected_hip_contour.npz"

if not geometry_file.exists():
    raise FileNotFoundError(geometry_file)
if not contour_file.exists():
    raise FileNotFoundError(contour_file)

with np.load(geometry_file) as data:
    yaw = float(data["original_yaw_degrees"])
    center = np.asarray(data["rotation_center"], dtype=float)

with np.load(contour_file) as data:
    print("Available contour arrays:")
    candidates = []
    for key in data.files:
        arr = np.asarray(data[key])
        print(f"  {key}: {arr.shape}")
        if arr.ndim == 2 and arr.shape[0] >= 10 and arr.shape[1] in (2, 3):
            candidates.append((key, arr.copy()))

if not candidates:
    raise ValueError("No suitable contour point array found.")

# Select the largest stored point array.
key, points = max(candidates, key=lambda item: item[1].shape[0])
print(f"\nUsing contour array: {key}")

if points.shape[1] == 3:
    points_xz = points[:, [0, 2]]
else:
    points_xz = points[:, :2]

# Convert the original contour to the aligned horizontal frame.
# The saved contour uses X,Z coordinates.
c = np.cos(np.radians(yaw))
s = np.sin(np.radians(yaw))

shifted_x = points_xz[:, 0] - center[0]
shifted_z = points_xz[:, 1] - center[2]

aligned_x = c * shifted_x + s * shifted_z
aligned_z = -s * shifted_x + c * shifted_z

aligned = np.column_stack([aligned_x, aligned_z])

# Remove a duplicated closing point if present.
if np.linalg.norm(aligned[0] - aligned[-1]) < 1e-8:
    aligned = aligned[:-1]

closed = np.vstack([aligned, aligned[0]])
edges = np.diff(closed, axis=0)

perimeter = np.linalg.norm(edges, axis=1).sum()
area = 0.5 * abs(
    np.dot(aligned[:, 0], np.roll(aligned[:, 1], -1))
    - np.dot(aligned[:, 1], np.roll(aligned[:, 0], -1))
)

width = np.ptp(aligned[:, 0])
depth = np.ptp(aligned[:, 1])

known_height_cm = 170.0
mesh_height_units = 1.77353847
cm_per_unit = known_height_cm / mesh_height_units

print("\n" + "=" * 64)
print("ALIGNED HIP CONTOUR VALIDATION")
print("=" * 64)
print(f"Estimated yaw correction: {yaw:.3f} degrees")
print(f"Contour points:          {len(aligned)}")
print(f"Perimeter:               {perimeter:.6f} units")
print(f"Area:                    {area:.6f} units²")
print(f"Aligned width:           {width:.6f} units")
print(f"Aligned depth:           {depth:.6f} units")

print("\nHEIGHT-SCALED GEOMETRIC ESTIMATES")
print(f"Scale:                   {cm_per_unit:.4f} cm/unit")
print(f"Circumference candidate: {perimeter * cm_per_unit:.2f} cm")
print(f"Width candidate:         {width * cm_per_unit:.2f} cm")
print(f"Depth candidate:         {depth * cm_per_unit:.2f} cm")

print("\nThese are reconstructed-mesh estimates, not validated")
print("physical body measurements.")

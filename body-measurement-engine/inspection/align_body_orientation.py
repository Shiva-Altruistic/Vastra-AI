from pathlib import Path
import sys
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from measurement_engine.io.sam3d_adapter import load_sam3d_output

NPZ = Path("outputs/person_person_0.npz")
if not NPZ.exists():
    raise FileNotFoundError(f"SAM 3D output not found: {NPZ}")

data = load_sam3d_output(NPZ)
vertices = data.vertices.copy()
keypoints = data.aligned_keypoints.copy()

PAIRS = {
    "shoulders": (5, 6),
    "hips": (9, 10),
    "knees": (11, 12),
    "ankles": (13, 14),
}

# Estimate the lateral body direction from bilateral landmarks.
directions = []
print("=" * 68)
print("BODY ORIENTATION ESTIMATION")
print("=" * 68)

for name, (left_idx, right_idx) in PAIRS.items():
    delta = keypoints[left_idx] - keypoints[right_idx]
    horizontal = np.array([delta[0], delta[2]])
    norm = np.linalg.norm(horizontal)

    if norm < 1e-8:
        raise ValueError(f"Invalid bilateral direction for {name}")

    unit = horizontal / norm
    directions.append(unit)

    angle = np.degrees(np.arctan2(unit[1], unit[0]))
    print(f"{name:12s}: lateral direction angle = {angle:.2f} degrees")

# Circular mean of the four normalized lateral directions.
directions = np.asarray(directions)
mean_direction = directions.mean(axis=0)
mean_direction /= np.linalg.norm(mean_direction)

yaw_rad = np.arctan2(mean_direction[1], mean_direction[0])
yaw_deg = np.degrees(yaw_rad)

print(f"\nEstimated horizontal body yaw: {yaw_deg:.2f} degrees")

# Rotate X-Z coordinates so the estimated lateral axis aligns with +X.
c = np.cos(yaw_rad)
s = np.sin(yaw_rad)

# Rotate around the horizontal center of the mesh, preserving its location.
center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0

def rotate_points(points):
    shifted = points - center
    result = shifted.copy()
    result[:, 0] = c * shifted[:, 0] + s * shifted[:, 2]
    result[:, 2] = -s * shifted[:, 0] + c * shifted[:, 2]
    return result + center

aligned_vertices = rotate_points(vertices)
aligned_keypoints = rotate_points(keypoints)

print("\n" + "=" * 68)
print("POST-ALIGNMENT BILATERAL CHECK")
print("=" * 68)

for name, (left_idx, right_idx) in PAIRS.items():
    delta = aligned_keypoints[left_idx] - aligned_keypoints[right_idx]
    angle = np.degrees(np.arctan2(delta[2], delta[0]))

    print(f"\n{name.upper()}")
    print(f"  Horizontal separation: {np.hypot(delta[0], delta[2]):.5f}")
    print(f"  Residual depth difference: {delta[2]:.5f}")
    print(f"  Residual angle: {angle:.2f} degrees")
    print(f"  Vertical difference: {abs(delta[1]):.5f}")

# Save a separate aligned mesh and aligned landmark file.
output_dir = Path("body-measurement-engine/outputs")
output_dir.mkdir(parents=True, exist_ok=True)

aligned_mesh = trimesh.Trimesh(
    vertices=aligned_vertices,
    faces=data.faces,
    process=False,
)

mesh_path = output_dir / "body_aligned.ply"
npz_path = output_dir / "body_aligned_geometry.npz"

aligned_mesh.export(mesh_path)

np.savez_compressed(
    npz_path,
    vertices=aligned_vertices,
    faces=data.faces,
    aligned_keypoints=aligned_keypoints,
    original_yaw_degrees=yaw_deg,
    rotation_center=center,
)

print("\n" + "=" * 68)
print("ALIGNMENT OUTPUT")
print("=" * 68)
print(f"Aligned mesh: {mesh_path}")
print(f"Aligned geometry: {npz_path}")
print(f"Original mesh bounds:\n{data.mesh.bounds}")
print(f"Aligned mesh bounds:\n{aligned_mesh.bounds}")
print("\nOriginal SAM 3D files were not modified.")
print("BODY ORIENTATION ALIGNMENT COMPLETE")

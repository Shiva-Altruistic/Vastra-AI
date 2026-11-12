import cv2
import csv
import mediapipe as mp
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGE = Path("test_images/person_3.jpeg")

MODEL = Path("phase3_2/models/face_landmarker.task")
OUT = Path("phase3_2")
OUT.mkdir(exist_ok=True)

if not IMAGE.exists():
    raise FileNotFoundError(f"Image not found: {IMAGE}")

if not MODEL.exists() or MODEL.stat().st_size < 100000:
    raise RuntimeError(f"Face Landmarker model missing or invalid: {MODEL}")

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError("OpenCV could not read the input image.")

height, width = image.shape[:2]
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb
)

base_options = python.BaseOptions(
    model_asset_path=str(MODEL)
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True
)

with vision.FaceLandmarker.create_from_options(options) as detector:
    result = detector.detect(mp_image)

if not result.face_landmarks:
    raise RuntimeError(
        "No face detected. Check that the input image contains a visible face."
    )

landmarks = result.face_landmarks[0]

csv_path = OUT / "face_landmarks_2d.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "landmark_id", "x_px", "y_px", "z_relative",
        "x_normalized", "y_normalized", "z_normalized"
    ])

    for idx, p in enumerate(landmarks):
        writer.writerow([
            idx,
            p.x * width,
            p.y * height,
            p.z * width,
            p.x,
            p.y,
            p.z
        ])

overlay = image.copy()

for p in landmarks:
    x = int(round(p.x * width))
    y = int(round(p.y * height))
    cv2.circle(overlay, (x, y), 1, (0, 255, 0), -1)

overlay_path = OUT / "face_landmarks_2d_overlay.jpg"
cv2.imwrite(str(overlay_path), overlay)

xs = [p.x * width for p in landmarks]
ys = [p.y * height for p in landmarks]

print("\n========== FACE LANDMARK RESULTS ==========")
print("MediaPipe version:", mp.__version__)
print("Image dimensions:", width, "x", height)
print("Detected faces:", len(result.face_landmarks))
print("Landmark count:", len(landmarks))
print(
    "Face bounding box:",
    round(min(xs), 1), round(min(ys), 1),
    round(max(xs), 1), round(max(ys), 1)
)
print("CSV:", csv_path)
print("Overlay:", overlay_path)

if result.face_blendshapes:
    print("Blendshape categories:", len(result.face_blendshapes[0]))

if result.facial_transformation_matrixes:
    print("Facial transformation matrix: available")

print("===========================================\n")

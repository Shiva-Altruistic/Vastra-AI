import cv2
import csv
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGE = Path("test_images/person_3.jpeg")
MODEL = "phase3_2/models/face_landmarker.task"
OUT = Path("phase3_2/diagnostics")
OUT.mkdir(parents=True, exist_ok=True)

# Exact crop used for successful detection
X1, Y1, X2, Y2 = 580, 510, 740, 680
SCALE = 4

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError(f"Cannot load image: {IMAGE}")

height, width = image.shape[:2]
crop = image[Y1:Y2, X1:X2]
enlarged = cv2.resize(
    crop, None, fx=SCALE, fy=SCALE,
    interpolation=cv2.INTER_CUBIC
)

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.2,
    min_face_presence_confidence=0.2
)

rgb = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

with vision.FaceLandmarker.create_from_options(options) as detector:
    result = detector.detect(mp_image)

if not result.face_landmarks:
    raise RuntimeError("Face detection failed during export.")

landmarks = result.face_landmarks[0]

csv_path = OUT / "face_landmarks_original_coordinates.csv"
overlay = image.copy()

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "landmark_index",
        "crop_x_normalized",
        "crop_y_normalized",
        "original_x_px",
        "original_y_px",
        "image_x_normalized",
        "image_y_normalized",
        "mediapipe_z"
    ])

    for index, p in enumerate(landmarks):
        # Map normalized crop coordinates back to original image.
        original_x = X1 + p.x * (X2 - X1)
        original_y = Y1 + p.y * (Y2 - Y1)

        writer.writerow([
            index,
            p.x,
            p.y,
            original_x,
            original_y,
            original_x / width,
            original_y / height,
            p.z
        ])

        cv2.circle(
            overlay,
            (round(original_x), round(original_y)),
            2, (0, 255, 0), -1
        )

overlay_path = OUT / "face_landmarks_full_image.jpg"
cv2.imwrite(str(overlay_path), overlay)

print("EXPORT SUCCESS")
print("Landmarks:", len(landmarks))
print("Original image dimensions:", width, "x", height)
print("CSV:", csv_path)
print("Full image overlay:", overlay_path)
print("Coordinate mapping: original image pixels")

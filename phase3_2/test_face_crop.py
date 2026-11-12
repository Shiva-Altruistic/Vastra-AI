import cv2
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGE = Path("test_images/person_3.jpeg")
MODEL = "phase3_2/models/face_landmarker.task"
OUT = Path("phase3_2/diagnostics")
OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError(f"Cannot load {IMAGE}")

h, w = image.shape[:2]

# Approximate face region identified from the reference photograph.
x1, y1, x2, y2 = 580, 510, 740, 680
crop = image[y1:y2, x1:x2]

if crop.size == 0:
    raise RuntimeError("Invalid face crop")

# Enlarge the face for landmark detection.
scale = 4
enlarged = cv2.resize(
    crop, None, fx=scale, fy=scale,
    interpolation=cv2.INTER_CUBIC
)

cv2.imwrite(str(OUT / "person_3_face_crop.jpg"), enlarged)

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.2,
    min_face_presence_confidence=0.2
)

rgb = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb
)

with vision.FaceLandmarker.create_from_options(options) as detector:
    result = detector.detect(mp_image)

if not result.face_landmarks:
    print("No face detected in the enlarged crop.")
    print("Crop saved:", OUT / "person_3_face_crop.jpg")
    raise SystemExit(1)

landmarks = result.face_landmarks[0]
overlay = enlarged.copy()
eh, ew = overlay.shape[:2]

for p in landmarks:
    cv2.circle(
        overlay,
        (int(p.x * ew), int(p.y * eh)),
        2, (0, 255, 0), -1
    )

cv2.imwrite(str(OUT / "person_3_face_landmarks.jpg"), overlay)

print("\nFACE DETECTION SUCCESS")
print("Landmarks:", len(landmarks))
print("Original crop:", x1, y1, x2, y2)
print("Enlarged dimensions:", ew, "x", eh)
print("Landmark overlay:", OUT / "person_3_face_landmarks.jpg")
print("Face crop:", OUT / "person_3_face_crop.jpg")

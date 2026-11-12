import cv2
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGE = Path(
    "reconstruction-api/outputs/jobs/"
    "6c15a1af-76b0-4aa8-b5fe-f19592ab5327/"
    "input/person.jpg"
)

MODEL = "phase3_2/models/face_landmarker.task"
OUT = Path("phase3_2/diagnostics")
OUT.mkdir(parents=True, exist_ok=True)

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError(f"Cannot read {IMAGE}")

print("Original image:", image.shape)
print("Testing rotations, resolutions and detection thresholds...")

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=5,
    min_face_detection_confidence=0.15,
    min_face_presence_confidence=0.15,
    min_tracking_confidence=0.15
)

tests = []

for rotation in [0, 90, 180, 270]:
    if rotation == 0:
        rotated = image.copy()
    elif rotation == 90:
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    elif rotation == 180:
        rotated = cv2.rotate(image, cv2.ROTATE_180)
    else:
        rotated = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

    for max_side in [None, 1280, 1920]:
        if max_side is None:
            candidate = rotated.copy()
        else:
            h, w = rotated.shape[:2]
            scale = min(1.0, max_side / max(h, w))
            candidate = cv2.resize(
                rotated,
                (int(w * scale), int(h * scale))
            )

        tests.append((rotation, max_side, candidate))

with vision.FaceLandmarker.create_from_options(options) as detector:
    for rotation, max_side, candidate in tests:
        rgb = cv2.cvtColor(candidate, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)
        count = len(result.face_landmarks)

        label = f"rotation_{rotation}_size_{max_side or 'original'}"
        print(f"{label}: {count} face(s)")

        if count:
            overlay = candidate.copy()
            h, w = overlay.shape[:2]

            for face in result.face_landmarks:
                for p in face:
                    cv2.circle(
                        overlay,
                        (int(p.x * w), int(p.y * h)),
                        1,
                        (0, 255, 0),
                        -1
                    )

            output = OUT / f"{label}.jpg"
            cv2.imwrite(str(output), overlay)
            print("  Landmark overlay:", output)

print("\nDiagnostic completed.")

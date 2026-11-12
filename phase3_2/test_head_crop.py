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

image = cv2.imread(str(IMAGE))
if image is None:
    raise RuntimeError(f"Cannot read {IMAGE}")

h, w = image.shape[:2]
print("Image dimensions:", w, "x", h)

# Test several upper-image crops at enlarged resolutions.
regions = {
    "top_20_percent": image[:int(h * 0.20), :],
    "top_30_percent": image[:int(h * 0.30), :],
    "top_40_percent": image[:int(h * 0.40), :],
    "top_half": image[:int(h * 0.50), :],
}

options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.IMAGE,
    num_faces=5,
    min_face_detection_confidence=0.15,
    min_face_presence_confidence=0.15
)

out = Path("phase3_2/diagnostics")
out.mkdir(parents=True, exist_ok=True)

with vision.FaceLandmarker.create_from_options(options) as detector:
    for name, crop in regions.items():
        for scale in [1.0, 2.0, 3.0]:
            enlarged = cv2.resize(
                crop, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

            rgb = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )
            result = detector.detect(mp_image)

            count = len(result.face_landmarks)
            print(f"{name}, scale={scale}: {count} face(s)")

            if count:
                overlay = enlarged.copy()
                eh, ew = overlay.shape[:2]

                for face in result.face_landmarks:
                    for p in face:
                        cv2.circle(
                            overlay,
                            (int(p.x * ew), int(p.y * eh)),
                            2, (0, 255, 0), -1
                        )

                path = out / f"{name}_scale_{scale}.jpg"
                cv2.imwrite(str(path), overlay)
                print("  Saved:", path)

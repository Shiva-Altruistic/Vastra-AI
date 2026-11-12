
"""
MHR70 landmark mapping for the SAM 3D Body measurement engine.

Source:
SAM 3D Body - sam_3d_body/metadata/mhr70.py

The indices below preserve the original mhr_names ordering.
Do not apply MHR70_PERMUTATION unless explicitly converting
to another keypoint convention.
"""

MHR70_NAMES = [
    "nose",
    "left-eye", "right-eye",
    "left-ear", "right-ear",
    "left-shoulder", "right-shoulder",
    "left-elbow", "right-elbow",
    "left-hip", "right-hip",
    "left-knee", "right-knee",
    "left-ankle", "right-ankle",
    "left-big-toe-tip", "left-small-toe-tip", "left-heel",
    "right-big-toe-tip", "right-small-toe-tip", "right-heel",
    "right-thumb-tip", "right-thumb-first-joint",
    "right-thumb-second-joint", "right-thumb-third-joint",
    "right-index-tip", "right-index-first-joint",
    "right-index-second-joint", "right-index-third-joint",
    "right-middle-tip", "right-middle-first-joint",
    "right-middle-second-joint", "right-middle-third-joint",
    "right-ring-tip", "right-ring-first-joint",
    "right-ring-second-joint", "right-ring-third-joint",
    "right-pinky-tip", "right-pinky-first-joint",
    "right-pinky-second-joint", "right-pinky-third-joint",
    "right-wrist",
    "left-thumb-tip", "left-thumb-first-joint",
    "left-thumb-second-joint", "left-thumb-third-joint",
    "left-index-tip", "left-index-first-joint",
    "left-index-second-joint", "left-index-third-joint",
    "left-middle-tip", "left-middle-first-joint",
    "left-middle-second-joint", "left-middle-third-joint",
    "left-ring-tip", "left-ring-first-joint",
    "left-ring-second-joint", "left-ring-third-joint",
    "left-pinky-tip", "left-pinky-first-joint",
    "left-pinky-second-joint", "left-pinky-third-joint",
    "left-wrist",
    "left-olecranon", "right-olecranon",
    "left-cubital-fossa", "right-cubital-fossa",
    "left-acromion", "right-acromion",
    "neck",
]

MHR70_INDEX = {
    name: index for index, name in enumerate(MHR70_NAMES)
}

BODY_LANDMARKS = {
    "nose": 0,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_hip": 9,
    "right_hip": 10,
    "left_knee": 11,
    "right_knee": 12,
    "left_ankle": 13,
    "right_ankle": 14,
    "left_wrist": 62,
    "right_wrist": 41,
    "left_acromion": 67,
    "right_acromion": 68,
    "neck": 69,
}

FEET_LANDMARKS = {
    "left_big_toe": 15,
    "left_small_toe": 16,
    "left_heel": 17,
    "right_big_toe": 18,
    "right_small_toe": 19,
    "right_heel": 20,
}

HAND_LANDMARKS = {
    "right_hand": list(range(21, 42)),
    "left_hand": list(range(42, 63)),
}

ADDITIONAL_ARM_LANDMARKS = {
    "left_olecranon": 63,
    "right_olecranon": 64,
    "left_cubital_fossa": 65,
    "right_cubital_fossa": 66,
    "left_acromion": 67,
    "right_acromion": 68,
}


def validate_mhr70(keypoints):
    """Validate the shape and numerical integrity of MHR70 coordinates."""
    import numpy as np

    keypoints = np.asarray(keypoints)

    if keypoints.shape != (70, 3):
        raise ValueError(
            f"Expected keypoints shape (70, 3), got {keypoints.shape}"
        )

    if not np.isfinite(keypoints).all():
        raise ValueError("Keypoints contain NaN or infinite values.")

    return True


def get_landmark(keypoints, name):
    """Return one landmark's 3D coordinate by its semantic name."""
    validate_mhr70(keypoints)

    if name not in MHR70_INDEX:
        raise KeyError(f"Unknown MHR70 landmark: {name}")

    return keypoints[MHR70_INDEX[name]].copy()


def get_body_landmarks(keypoints):
    """Return named body landmarks without changing source ordering."""
    validate_mhr70(keypoints)

    return {
        name: keypoints[index].copy()
        for name, index in BODY_LANDMARKS.items()
    }


if len(MHR70_NAMES) != 70:
    raise RuntimeError(
        f"MHR70 mapping must contain 70 names, got {len(MHR70_NAMES)}"
    )

if len(MHR70_INDEX) != 70:
    raise RuntimeError("MHR70 landmark names must be unique.")

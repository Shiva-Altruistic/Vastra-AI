import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = PROJECT_ROOT / "body-measurement-engine"
SOURCE_ROOT = ENGINE_ROOT / "src" / "measurement_engine"

sys.path.insert(0, str(SOURCE_ROOT))

from measurement_engine.io.sam3d_adapter import load_sam3d_output


REPORT_PATH = (
    ENGINE_ROOT
    / "outputs"
    / "stage15b_traceability"
    / "body_measurement_report.json"
)


def sha256_file(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def sha256_array(array, dtype):
    array = np.ascontiguousarray(array, dtype=dtype)

    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("utf-8"))
    digest.update(array.dtype.str.encode("utf-8"))
    digest.update(array.tobytes(order="C"))

    return digest.hexdigest()


def sha256_json(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def check(label, actual, expected):
    passed = actual == expected

    print(
        f"[{'PASS' if passed else 'FAIL'}] {label}"
    )

    if not passed:
        print("  Expected:", expected)
        print("  Actual:  ", actual)

    return passed


def main():
    if not REPORT_PATH.exists():
        raise FileNotFoundError(REPORT_PATH)

    report = json.loads(REPORT_PATH.read_text())
    trace = report["traceability"]

    failures = []

    print("=" * 68)
    print("STAGE 15C - INDEPENDENT TRACEABILITY AUDIT")
    print("=" * 68)

    # 1. Verify original source artifact.
    input_path = Path(trace["input_artifact"]["path"])

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    actual_input_hash = sha256_file(input_path)

    failures.append(
        not check(
            "Original NPZ SHA-256",
            actual_input_hash,
            trace["input_artifact"]["sha256"],
        )
    )

    # 2. Reload through the production SAM3D adapter.
    body = load_sam3d_output(input_path)

    actual_vertices_hash = sha256_array(
        body.vertices, "<f8"
    )

    actual_faces_hash = sha256_array(
        body.faces, "<i8"
    )

    actual_geometry_hash = sha256_json({
        "vertices_sha256": actual_vertices_hash,
        "faces_sha256": actual_faces_hash,
    })

    mesh_record = trace["mesh_geometry"]

    failures.append(
        not check(
            "Mesh vertex fingerprint",
            actual_vertices_hash,
            mesh_record["vertices_sha256"],
        )
    )

    failures.append(
        not check(
            "Mesh face fingerprint",
            actual_faces_hash,
            mesh_record["faces_sha256"],
        )
    )

    failures.append(
        not check(
            "Combined mesh fingerprint",
            actual_geometry_hash,
            mesh_record["combined_geometry_sha256"],
        )
    )

    failures.append(
        not check(
            "Mesh vertex count",
            len(body.vertices),
            mesh_record["vertex_count"],
        )
    )

    failures.append(
        not check(
            "Mesh face count",
            len(body.faces),
            mesh_record["face_count"],
        )
    )

    # 3. Verify aligned MHR70 landmarks.
    actual_keypoint_hash = sha256_array(
        body.aligned_keypoints, "<f8"
    )

    landmark_record = trace["aligned_landmarks"]

    failures.append(
        not check(
            "Aligned landmark fingerprint",
            actual_keypoint_hash,
            landmark_record["sha256"],
        )
    )

    failures.append(
        not check(
            "Aligned landmark count",
            len(body.aligned_keypoints),
            landmark_record["count"],
        )
    )

    # 4. Verify engine source fingerprint.
    source_files = sorted(SOURCE_ROOT.rglob("*.py"))

    engine_digest = hashlib.sha256()

    for source_file in source_files:
        relative_path = source_file.relative_to(
            SOURCE_ROOT
        ).as_posix()

        engine_digest.update(relative_path.encode("utf-8"))
        engine_digest.update(source_file.read_bytes())

    failures.append(
        not check(
            "Engine source fingerprint",
            engine_digest.hexdigest(),
            trace["engine_source"]["sha256"],
        )
    )

    failures.append(
        not check(
            "Engine Python file count",
            len(source_files),
            trace["engine_source"]["python_file_count"],
        )
    )

    # 5. Verify calibration configuration fingerprint.
    calibration = trace["calibration"]

    calibration_config = {
        key: value
        for key, value in calibration.items()
        if key != "configuration_sha256"
    }

    actual_calibration_hash = sha256_json(
        calibration_config
    )

    failures.append(
        not check(
            "Calibration configuration fingerprint",
            actual_calibration_hash,
            calibration["configuration_sha256"],
        )
    )

    # 6. Verify report consistency.
    report_calibration = report["calibration"]

    failures.append(
        not check(
            "Calibration height consistency",
            calibration["height_cm"],
            report_calibration["known_height_cm"],
        )
    )

    failures.append(
        not check(
            "Calibration scale consistency",
            calibration["scale_cm_per_model_unit"],
            report_calibration["cm_per_model_unit"],
        )
    )

    failures.append(
        not check(
            "Height verification consistency",
            calibration["height_verified"],
            report_calibration["height_calibration_verified"],
        )
    )

    print("\n" + "=" * 68)

    failure_count = sum(failures)

    if failure_count:
        print(
            f"STAGE 15C FAILED: {failure_count} "
            "verification check(s) failed."
        )
        raise SystemExit(1)

    print("STAGE 15C: ALL INDEPENDENT CHECKS PASSED")
    print("Source artifact, mesh, landmarks, engine and calibration match.")
    print("=" * 68)


if __name__ == "__main__":
    main()

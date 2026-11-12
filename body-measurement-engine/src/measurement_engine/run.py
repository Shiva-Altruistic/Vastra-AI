import hashlib
import platform
import sys
import argparse
import csv
import json
import tempfile
from datetime import datetime, timezone
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from measurement_engine.io.sam3d_adapter import load_sam3d_output
from measurement_engine.calibration import calibrate_from_height
from measurement_engine.hip_plane_selector import select_hip_plane
from measurement_engine.upper_thigh_tracker import track_upper_thighs
from measurement_engine.upper_torso_tracker import track_upper_torso_profile
from measurement_engine.torso_extractor import extract_torso_contour
from measurement_engine.chest_plane_calibrator import calibrate_chest_plane
from measurement_engine.limb_tracker import (
    track_limb_profiles,
    save_limb_profiles,
)
from measurement_engine.measurement_validator import evaluate_validation_csv

from measurement_engine.anatomical_measurement_extractor import (
    extract_anatomical_measurements,
)


def json_safe(value):
    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def midpoint(a, b):
    return (np.asarray(a, dtype=float) + np.asarray(b, dtype=float)) / 2.0


def run_engine(
    input_path,
    height_cm,
    output_dir,
    chest_height_cm=None,
    height_verified=False,
    height_source=None,
):
    height_verified = bool(height_verified)
    height_source = (height_source or "").strip()

    if height_verified and not height_source:
        raise ValueError(
            "Verified height requires --height-source describing "
            "the independent measurement method."
        )

    if not height_verified and not height_source:
        height_source = "CLI_ARGUMENT_UNVERIFIED"

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    diagnostics_dir = output_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print("UNIFIED BODY MEASUREMENT ENGINE")
    print("=" * 68)

    # 1. Load SAM 3D output and align landmarks with exported mesh.
    print("\n[1/8] Loading SAM 3D reconstruction...")
    body = load_sam3d_output(input_path)
    mesh = body.mesh
    keypoints = body.aligned_keypoints

    print(f"Vertices: {len(body.vertices)}")
    print(f"Faces:    {len(body.faces)}")
    print(f"Mesh watertight: {mesh.is_watertight}")

    # 2. Calibrate physical scale from known subject height.
    print("\n[2/8] Calibrating mesh scale...")
    calibration = calibrate_from_height(mesh, height_cm)
    scale = calibration.cm_per_model_unit

    print(f"Known height: {height_cm:.2f} cm")
    print(f"Mesh height:  {calibration.mesh_height_units:.6f} units")
    print(f"Scale:        {scale:.4f} cm/unit")

    # MHR70: shoulders 5,6 and hips 9,10.
    shoulder = midpoint(keypoints[5], keypoints[6])
    hip = midpoint(keypoints[9], keypoints[10])

    if shoulder[1] <= hip[1]:
        raise ValueError("Aligned shoulder landmarks are not above hip landmarks.")

    report = {
        "report_schema_version": "2.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "engine": "SAM3D Unified Body Measurement Engine",
        "input_file": str(Path(input_path).resolve()),
        "calibration": {
            "known_height_cm": float(height_cm),
            "height_calibration_verified": height_verified,
            "height_status": "VERIFIED" if height_verified else "UNVERIFIED",
            "height_source": height_source,
            "height_verification_method": (
                "USER_ATTESTED_INDEPENDENT_MEASUREMENT"
                if height_verified else None
            ),
            "height_verification_recorded_at_utc": (
                datetime.now(timezone.utc).isoformat()
                if height_verified else None
            ),
            "mesh_height_units": calibration.mesh_height_units,
            "cm_per_model_unit": scale,
            "assumption": "Mesh Y-axis represents full body height",
            "limitations": [
                *([] if height_verified else [
                    "The supplied height has not been independently verified."
                ]),
                "Height provenance is user-attested and is not independently "
                "verified by this software.",
                "Global scale calibration does not correct local reconstruction errors.",
            ],
        },
        "landmarks": {
            "shoulder_midpoint": shoulder.tolist(),
            "hip_midpoint": hip.tolist(),
        },
        "measurements": {},
        "profiles": {},
        "limitations": [
            "Global height calibration does not correct local reconstruction errors.",
            "Geometric measurements are not automatically equivalent to tape measurements.",
            "Single-view reconstruction may contain clothing, pose and occlusion errors.",
            "Tracker scores are heuristic and are not probabilities or accuracy estimates.",
        ],
    }

    # 3. Hip-plane selection.
    print("\n[3/8] Selecting hip plane...")

    # The existing selector expects aligned_keypoints in its NPZ.
    # Create an adapter-compatible temporary input without modifying SAM output.
    with tempfile.TemporaryDirectory(dir=output_dir) as temp_dir:
        selector_input = Path(temp_dir) / "aligned_selector_input.npz"

        np.savez_compressed(
            selector_input,
            vertices=body.vertices,
            faces=body.faces,
            aligned_keypoints=keypoints,
        )

        select_hip_plane(selector_input, diagnostics_dir)

    hip_csv = diagnostics_dir / "hip_plane_candidates.csv"

    if hip_csv.exists():
        with hip_csv.open(newline="") as f:
            candidates = list(csv.DictReader(f))

        if candidates:
            selected = candidates[0]
            report["measurements"]["hip_plane"] = {
                "status": "GEOMETRIC_CANDIDATE_NOT_TAPE_VALIDATED",
                "measurement_type": "HIP_REGION_CROSS_SECTION_PERIMETER",
                "perimeter_cm": float(selected["perimeter"]) * scale,
                "width_cm": float(selected["width"]) * scale,
                "depth_cm": float(selected["depth"]) * scale,
                "area_cm2": float(selected["area"]) * scale**2,
                "plane_y": float(selected["y"]),
                "heuristic_score": float(selected["total_score"]),
                "heuristic_score_is_accuracy": False,
            }
        else:
            report["measurements"]["hip_plane"] = {
                "status": "NO_CANDIDATES"
            }
    else:
        report["measurements"]["hip_plane"] = {
            "status": "SELECTOR_OUTPUT_NOT_FOUND"
        }

    # 4. Upper-thigh tracking.
    print("\n[4/8] Tracking upper thighs...")

    hip_y = float(hip[1])
    hip_center_xz = hip[[0, 2]]

    offsets_cm = np.arange(10.3, 20.001, 0.1)
    y_levels = hip_y - offsets_cm / scale

    # Do not sample below the mesh.
    y_levels = y_levels[
        (y_levels >= mesh.bounds[0, 1])
        & (y_levels <= mesh.bounds[1, 1])
    ]

    thigh_result = track_upper_thighs(
        mesh,
        hip_center_xz=hip_center_xz,
        y_levels=y_levels,
    )

    thigh_sections = thigh_result["sections"]

    if thigh_sections:
        selected_y = thigh_result["persistent_onset_y"]

        if selected_y is None:
            selected_section = thigh_sections[0]
            selection_status = "FIRST_DETECTED_PAIR_NO_PERSISTENT_ONSET"
        else:
            selected_section = min(
                thigh_sections,
                key=lambda item: abs(item.y - selected_y),
            )
            selection_status = "PERSISTENT_PAIR_ONSET"

        report["measurements"]["upper_thigh"] = {
            "status": "GEOMETRIC_PAIR_NOT_TAPE_VALIDATED",
            "selection_status": selection_status,
            "positive_x_side_perimeter_cm":
                selected_section.positive_perimeter * scale,
            "negative_x_side_perimeter_cm":
                selected_section.negative_perimeter * scale,
            "positive_x_side_width_cm":
                selected_section.positive_width * scale,
            "negative_x_side_width_cm":
                selected_section.negative_width * scale,
            "selected_y": selected_section.y,
            "pair_separation_cm":
                selected_section.pair_separation * scale,
            "area_ratio": selected_section.area_ratio,
            "tracking_score": selected_section.tracking_score,
            "detected_section_count": len(thigh_sections),
            "persistent_onset_y": thigh_result["persistent_onset_y"],
        }
    else:
        report["measurements"]["upper_thigh"] = {
            "status": "NO_VALID_THIGH_PAIR",
            "detected_section_count": 0,
        }

    report["profiles"]["upper_thigh"] = json_safe(thigh_result)

    # 5. Waist-region geometric profile.
    print("\n[5/8] Extracting torso and waist-region profile...")

    shoulder_center = (
        float(shoulder[1]),
        float(shoulder[0]),
        float(shoulder[2]),
    )
    hip_center = (
        float(hip[1]),
        float(hip[0]),
        float(hip[2]),
    )

    torso_candidates = []

    for fraction in np.arange(0.35, 0.651, 0.005):
        y = hip[1] + fraction * (shoulder[1] - hip[1])

        contour = extract_torso_contour(
            mesh,
            y,
            shoulder_center=shoulder_center,
            hip_center=hip_center,
        )

        if contour is not None:
            torso_candidates.append({
                "fraction": float(fraction),
                "perimeter_cm": contour.perimeter * scale,
                "width_cm": contour.width * scale,
                "depth_cm": contour.depth * scale,
                "area_cm2": contour.area * scale**2,
                "confidence_score": contour.confidence,
                "contour_count": contour.contour_count,
                "plane_y": contour.y,
            })

    if torso_candidates:
        waist_candidate = min(
            torso_candidates,
            key=lambda item: item["perimeter_cm"],
        )

        report["measurements"]["waist_region"] = {
            "status": "GEOMETRIC_WAIST_CANDIDATE_NOT_TAPE_VALIDATED",
            **waist_candidate,
        }
    else:
        report["measurements"]["waist_region"] = {
            "status": "NO_UNAMBIGUOUS_TORSO_CONTOUR"
        }

    report["profiles"]["torso_candidates"] = torso_candidates

    # 6. Upper torso profile.
    print("\n[6/8] Tracking upper torso...")

    upper_torso = track_upper_torso_profile(
        mesh,
        hip=hip,
        shoulder=shoulder,
        scale_cm_per_unit=scale,
    )

    accepted = [
        row for row in upper_torso
        if row.get("status") == "ACCEPTED_GEOMETRIC_PROFILE"
    ]

    report["profiles"]["upper_torso"] = json_safe(upper_torso)
    report["measurements"]["upper_torso_profile"] = {
        "status": (
            "GEOMETRIC_PROFILE_AVAILABLE"
            if accepted
            else "NO_ACCEPTED_UPPER_TORSO_SECTIONS"
        ),
        "accepted_section_count": len(accepted),
        "sampled_section_count": len(upper_torso),
        "anatomical_validation": "NOT_TAPE_VALIDATED",
        "note": "Profile sections are not automatically standard chest circumference.",
    }

    # 7. Optional chest-height calibration.
    print("\n[7/8] Chest-plane calibration...")

    if chest_height_cm is not None:
        chest_result = calibrate_chest_plane(
            mesh,
            hip=hip,
            shoulder=shoulder,
            chest_height_above_hip_cm=chest_height_cm,
            scale_cm_per_unit=scale,
        )
        report["measurements"]["requested_torso_level"] = json_safe(
            chest_result
        )
    else:
        report["measurements"]["requested_torso_level"] = {
            "status": "NOT_RUN",
            "reason": "Supply --chest-height-above-hip-cm to request a plane.",
        }

    # 8. Limb profiles and anatomical measurements.
    print("\n[8/8] Extracting anatomical limb measurements...")

    limb_result = track_limb_profiles(
        mesh=mesh,
        keypoints=keypoints,
        scale_cm_per_unit=scale,
    )

    limb_json_path, limb_csv_path = save_limb_profiles(
        limb_result,
        output_dir,
    )

    anatomical_limb_result = extract_anatomical_measurements(
        limb_result
    )

    report["profiles"]["limbs"] = json_safe(limb_result)
    report["measurements"]["anatomical_limb_measurements"] = json_safe(
        anatomical_limb_result
    )

    print("\nLimb profile outputs:")
    print("JSON:", limb_json_path)
    print("CSV: ", limb_csv_path)

    for limb_name, limb_data in anatomical_limb_result["measurements"].items():
        print(f"\n{limb_name.upper()}")

        for measurement_name in (
            "midpoint_girth",
            "maximum_observed_girth",
        ):
            measurement = limb_data.get(measurement_name)

            if not measurement:
                continue

            perimeter = measurement.get("perimeter_cm")
            if perimeter is not None:
                print(
                    f"{measurement_name}: {perimeter:.2f} cm "
                    f"({measurement.get('status')})"
                )

    print("\nBilateral comparisons:")
    for comparison_name, comparison in (
        anatomical_limb_result["bilateral_comparisons"].items()
    ):
        difference = comparison.get("percentage_difference")
        if difference is not None:
            print(f"{comparison_name}: {difference:.2f}% difference")
        else:
            print(f"{comparison_name}: {comparison.get('status')}")

    # Attach measurement provenance without changing existing measurements.
    measurement_definitions = {
        "hip_plane": {
            "definition": "Perimeter of the selected horizontal pelvic mesh contour.",
            "method": "Horizontal mesh cross-section and heuristic plane selection.",
            "anatomical_status": "GEOMETRIC_CANDIDATE",
        },
        "upper_thigh": {
            "definition": "Bilateral upper-thigh cross-section profiles.",
            "method": "Tracked horizontal mesh cross-sections.",
            "anatomical_status": "GEOMETRIC_PAIR",
        },
        "waist_region": {
            "definition": "Minimum-perimeter candidate in the scanned waist region.",
            "method": "Torso contour profile analysis.",
            "anatomical_status": "GEOMETRIC_CANDIDATE",
        },
        "upper_torso_profile": {
            "definition": "Tracked upper-torso contour profile.",
            "method": "Contour tracking with topology and continuity checks.",
            "anatomical_status": "GEOMETRIC_PROFILE",
        },
        "requested_torso_level": {
            "definition": "User-requested torso cross-section, if configured.",
            "method": "Height-based mesh cross-section calibration.",
            "anatomical_status": "REQUIRES_ANATOMICAL_VALIDATION",
        },
        "anatomical_limb_measurements": {
            "definition": "Arm, forearm and calf cross-section girths.",
            "method": "Limb-axis perpendicular mesh cross-sections.",
            "anatomical_status": "GEOMETRIC_PROFILE",
        },
    }

    report["measurement_metadata"] = {
        name: {
            "definition": definition["definition"],
            "extraction_method": definition["method"],
            "anatomical_status": definition["anatomical_status"],
            "unit": "cm",
            "scale_cm_per_model_unit": float(scale),
            "height_calibration_verified": height_verified,
            "reference_validation_status": "NOT_VALIDATED",
            "measurement_accuracy_claimed": False,
        }
        for name, definition in measurement_definitions.items()
        if name in report["measurements"]
    }

    report["validation"] = {
        "status": "NO_VERIFIED_REFERENCE_DATA",
        "reference_dataset": None,
        "accuracy_metrics": None,
        "note": (
            "Geometric estimates are not tape-validated. "
            "Run the validation evaluator with explicitly verified "
            "reference measurements."
        ),
    }

    # Evaluate only explicitly verified reference measurements.
    project_root = Path(__file__).resolve().parents[2]
    validation_csv = project_root / "validation" / "measurement_validation.csv"

    if validation_csv.exists():
        validation_result = evaluate_validation_csv(validation_csv)
        report["validation"] = {
            **json_safe(validation_result),
            "reference_dataset": str(validation_csv),
            "note": (
                "Metrics include only rows marked reference_status=verified. "
                "They measure agreement with supplied reference values, "
                "not universal model accuracy."
            ),
        }
    else:
        report["validation"] = {
            "status": "VALIDATION_DATASET_NOT_FOUND",
            "reference_dataset": str(validation_csv),
            "verified_sample_count": 0,
            "accuracy_metrics": None,
        }

    print("\\nValidation dataset:")
    print("File:", validation_csv)
    print("Status:", report["validation"]["status"])
    print(
        "Verified samples:",
        report["validation"].get("verified_sample_count", 0),
    )

    for measurement_type, metrics in report["validation"].get(
        "by_measurement_type", {}
    ).items():
        print(
            f"{measurement_type}: "
            f"MAE={metrics['mae_cm']:.2f} cm, "
            f"Bias={metrics['bias_cm']:.2f} cm, "
            f"RMSE={metrics['rmse_cm']:.2f} cm, "
            f"MAPE={metrics['mape_percent']:.2f}%"
        )


    # Stage 15B: reproducibility and artifact traceability.
    import importlib.metadata

    def sha256_file(file_path):
        digest = hashlib.sha256()
        with Path(file_path).open("rb") as handle:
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

    input_file = Path(input_path).resolve()

    source_root = Path(__file__).resolve().parent
    source_files = sorted(source_root.rglob("*.py"))

    engine_digest = hashlib.sha256()
    for source_file in source_files:
        relative_path = source_file.relative_to(source_root).as_posix()
        engine_digest.update(relative_path.encode("utf-8"))
        engine_digest.update(source_file.read_bytes())

    calibration_fingerprint = {
        "height_cm": float(height_cm),
        "height_verified": bool(height_verified),
        "height_source": height_source,
        "chest_height_above_hip_cm": (
            float(chest_height_cm)
            if chest_height_cm is not None
            else None
        ),
        "mesh_height_units": float(mesh.bounds[1][1] - mesh.bounds[0][1]),
        "scale_cm_per_model_unit": float(scale),
    }

    try:
        numpy_version = importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        numpy_version = np.__version__

    try:
        trimesh_version = importlib.metadata.version("trimesh")
    except importlib.metadata.PackageNotFoundError:
        trimesh_version = "UNKNOWN"

    report["traceability"] = {
        "traceability_schema_version": "1.0.0",
        "hash_algorithm": "SHA-256",
        "input_artifact": {
            "path": str(input_file),
            "file_name": input_file.name,
            "size_bytes": input_file.stat().st_size,
            "sha256": sha256_file(input_file),
        },
        "mesh_geometry": {
            "vertex_count": int(len(body.vertices)),
            "face_count": int(len(body.faces)),
            "vertices_sha256": sha256_array(body.vertices, "<f8"),
            "faces_sha256": sha256_array(body.faces, "<i8"),
            "combined_geometry_sha256": sha256_json({
                "vertices_sha256": sha256_array(body.vertices, "<f8"),
                "faces_sha256": sha256_array(body.faces, "<i8"),
            }),
        },
        "aligned_landmarks": {
            "count": int(len(keypoints)),
            "sha256": sha256_array(keypoints, "<f8"),
            "coordinate_system": "SAM3D_EXPORTED_MESH_COORDINATES",
        },
        "engine_source": {
            "root": str(source_root),
            "python_file_count": len(source_files),
            "sha256": engine_digest.hexdigest(),
        },
        "calibration": {
            **calibration_fingerprint,
            "configuration_sha256": sha256_json(
                calibration_fingerprint
            ),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "numpy_version": numpy_version,
            "trimesh_version": trimesh_version,
        },
    }

    # Export consolidated report.
    report_path = output_dir / "body_measurement_report.json"

    with report_path.open("w") as f:
        json.dump(json_safe(report), f, indent=2)

    print("\n" + "=" * 68)
    print("MEASUREMENT ENGINE SUMMARY")
    print("=" * 68)

    for name, result in report["measurements"].items():
        print(f"\n{name.upper()}")
        print(f"Status: {result.get('status', 'UNKNOWN')}")

        for key, value in result.items():
            if key.endswith("_cm") and isinstance(value, (int, float)):
                print(f"{key}: {value:.2f} cm")

    print("\nReport:", report_path)
    print("Diagnostics:", diagnostics_dir)
    print("=" * 68)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run the unified SAM 3D body measurement engine."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--height-cm", required=True, type=float)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--height-verified",
        action="store_true",
        help="Attest that the supplied height was independently measured.",
    )
    parser.add_argument(
        "--height-source",
        type=str,
        default=None,
        help="Describe the independent height measurement method.",
    )
    parser.add_argument(
        "--chest-height-above-hip-cm",
        type=float,
        default=None,
        help="Optional requested torso plane height above hip landmark.",
    )

    args = parser.parse_args()

    run_engine(
        input_path=args.input,
        height_cm=args.height_cm,
        output_dir=args.output,
        chest_height_cm=args.chest_height_above_hip_cm,
        height_verified=args.height_verified,
        height_source=args.height_source,
    )


if __name__ == "__main__":
    main()

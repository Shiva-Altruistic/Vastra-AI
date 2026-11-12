import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REGISTRY = ROOT / "validation" / "measurement_protocols.csv"
VALIDATION = ROOT / "validation" / "measurement_validation.csv"
GUIDE = ROOT / "validation" / "PHYSICAL_MEASUREMENT_PROTOCOL.md"
OUTPUT = ROOT / "validation" / "protocol_readiness_audit.csv"

EXPECTED = {
    "hip_region_perimeter": ("HIP-GEO-01", "NOT_COMPARABLE_YET"),
    "waist_region_perimeter": ("WAIST-GEO-01", "NOT_COMPARABLE_YET"),
    "upper_thigh_right": ("THIGH-GEO-01", "PROVISIONAL"),
    "upper_thigh_left": ("THIGH-GEO-01", "PROVISIONAL"),
    "upper_arm_midpoint_right": ("ARM-GEO-01", "PROVISIONAL"),
    "upper_arm_midpoint_left": ("ARM-GEO-01", "PROVISIONAL"),
    "forearm_midpoint_right": ("FOREARM-GEO-01", "PROVISIONAL"),
    "forearm_midpoint_left": ("FOREARM-GEO-01", "PROVISIONAL"),
    "calf_maximum_right": ("CALF-GEO-01", "PROVISIONAL"),
    "calf_maximum_left": ("CALF-GEO-01", "PROVISIONAL"),
    "chest_circumference": ("LEGACY-CHEST", "LEGACY_UNMAPPED"),
    "waist_circumference": ("LEGACY-WAIST", "LEGACY_UNMAPPED"),
    "hip_circumference": ("LEGACY-HIP", "LEGACY_UNMAPPED"),
    "upper_arm_midpoint": ("LEGACY-ARM", "LEGACY_UNMAPPED"),
    "forearm_midpoint": ("LEGACY-FOREARM", "LEGACY_UNMAPPED"),
    "calf_maximum": ("LEGACY-CALF", "LEGACY_UNMAPPED"),
}

def load_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Missing CSV header: {path}")
        return list(reader)

def main():
    for path in (REGISTRY, VALIDATION, GUIDE):
        if not path.exists():
            raise SystemExit(f"Required file missing: {path}")

    registry_rows = load_csv(REGISTRY)
    validation_rows = load_csv(VALIDATION)
    guide = GUIDE.read_text(encoding="utf-8").lower()

    registry = {}
    for row in registry_rows:
        measurement = row["measurement_type"].strip()
        if measurement in registry:
            raise SystemExit(f"Duplicate protocol: {measurement}")
        registry[measurement] = row

    results = []

    def record(check, passed, details):
        results.append({
            "check": check,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        })

    missing = sorted(set(EXPECTED) - set(registry))
    unexpected = sorted(set(registry) - set(EXPECTED))
    record(
        "Registry coverage",
        not missing and not unexpected,
        f"Missing={missing}; unexpected={unexpected}",
    )

    for measurement, (protocol_id, expected_status) in EXPECTED.items():
        row = registry.get(measurement)

        if row is None:
            record(f"Definition: {measurement}", False, "Missing registry entry")
            continue

        actual_id = row["protocol_id"].strip()
        actual_status = row["comparability_status"].strip()

        record(
            f"Definition: {measurement}",
            actual_id == protocol_id and actual_status == expected_status,
            f"Expected {protocol_id}/{expected_status}; "
            f"found {actual_id}/{actual_status}",
        )

    approved = {"COMPARABLE"}
    unapproved = {
        measurement
        for measurement, row in registry.items()
        if row["comparability_status"].strip() not in approved
    }

    violations = []
    for row in validation_rows:
        measurement = row["measurement_type"].strip()
        reference_status = row.get("reference_status", "").strip().lower()

        if reference_status == "verified" and measurement in unapproved:
            violations.append(measurement)

        if measurement not in registry:
            violations.append(f"UNMAPPED:{measurement}")

    record(
        "Validation approval enforcement",
        not violations,
        f"Unapproved verified or unmapped records: {violations}",
    )

    required_guide_terms = [
        "thigh-geo-01",
        "arm-geo-01",
        "forearm-geo-01",
        "calf-geo-01",
        "hip-geo-01",
        "waist-geo-01",
        "wrist-proxy",
        "height calibration requirement",
        "repeat-reading quality control",
    ]

    missing_terms = [
        term for term in required_guide_terms if term not in guide
    ]

    record(
        "Physical guide coverage",
        not missing_terms,
        f"Missing terms: {missing_terms}",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["check", "status", "details"],
        )
        writer.writeheader()
        writer.writerows(results)

    print("PROTOCOL READINESS AUDIT")
    print("=" * 65)

    for item in results:
        print(f"{item['status']:<6} {item['check']}")
        if item["status"] == "FAIL":
            print("       ", item["details"])

    passed = sum(item["status"] == "PASS" for item in results)
    failed = sum(item["status"] == "FAIL" for item in results)

    print("\nChecks passed:", passed)
    print("Checks failed:", failed)
    print("Validation records:", len(validation_rows))
    print("Output:", OUTPUT.relative_to(ROOT))

    if failed:
        raise SystemExit("PROTOCOL READINESS AUDIT: FAILED")

    print("\nPROTOCOL READINESS AUDIT: PASSED")
    print("This verifies protocol consistency, not measurement accuracy.")

if __name__ == "__main__":
    main()

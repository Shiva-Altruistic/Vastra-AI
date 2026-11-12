import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_FILE = ROOT / "validation" / "measurement_protocols.csv"
VALIDATION_FILE = ROOT / "validation" / "measurement_validation.csv"

APPROVED_STATUS = "COMPARABLE"

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

protocols = read_csv(PROTOCOL_FILE)
records = read_csv(VALIDATION_FILE)

protocol_map = {
    row["measurement_type"]: row
    for row in protocols
}

assert len(protocol_map) == len(protocols), "Duplicate protocol definitions"

issues = []
status_counts = Counter()
verified_count = 0
prediction_count = 0

for row in records:
    measurement = row["measurement_type"]
    reference_status = row.get("reference_status", "").strip().lower()

    protocol = protocol_map.get(measurement)

    if protocol is None:
        issues.append(f"{measurement}: missing protocol definition")
        continue

    protocol_status = protocol["comparability_status"].strip()
    status_counts[protocol_status] += 1

    if row.get("predicted_cm", "").strip():
        prediction_count += 1

    if reference_status == "verified":
        verified_count += 1

        if protocol_status != APPROVED_STATUS:
            issues.append(
                f"{measurement}: marked verified but protocol status is "
                f"{protocol_status}"
            )

print("VALIDATION PROTOCOL AUDIT")
print("=" * 55)
print("Validation records:", len(records))
print("Records with predictions:", prediction_count)
print("Verified references:", verified_count)
print("\nProtocol classifications:")

for status, count in sorted(status_counts.items()):
    print(f"  {status:<25} {count}")

if issues:
    print("\nPROTOCOL ISSUES:")
    for issue in issues:
        print(" -", issue)
    raise SystemExit("\nPROTOCOL AUDIT: FAILED")

print("\nPROTOCOL AUDIT: PASSED")
print("No verified reference violates the protocol gate.")

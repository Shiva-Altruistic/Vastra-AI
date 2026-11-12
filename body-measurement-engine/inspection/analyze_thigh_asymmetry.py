from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "inspection" / "upper_thigh_measurements_cm.csv"
OUT_CSV = ROOT / "inspection" / "thigh_asymmetry.csv"
OUT_PNG = ROOT / "inspection" / "thigh_asymmetry.png"

with SOURCE.open(newline="") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise RuntimeError("No calibrated thigh measurements found.")

y = np.array([float(r["height_from_hip_cm"]) for r in rows])
positive = np.array([float(r["positive_perimeter_cm"]) for r in rows])
negative = np.array([float(r["negative_perimeter_cm"]) for r in rows])

difference = positive - negative
absolute_difference = np.abs(difference)
mean_perimeter = (positive + negative) / 2
asymmetry_percent = absolute_difference / mean_perimeter * 100

with OUT_CSV.open("w", newline="") as f:
    fields = [
        "height_from_hip_cm",
        "positive_perimeter_cm",
        "negative_perimeter_cm",
        "signed_difference_cm",
        "absolute_difference_cm",
        "asymmetry_percent",
    ]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for i in range(len(rows)):
        writer.writerow({
            "height_from_hip_cm": y[i],
            "positive_perimeter_cm": positive[i],
            "negative_perimeter_cm": negative[i],
            "signed_difference_cm": difference[i],
            "absolute_difference_cm": absolute_difference[i],
            "asymmetry_percent": asymmetry_percent[i],
        })

positive_max = int(np.argmax(positive))
negative_max = int(np.argmax(negative))
max_diff = int(np.argmax(absolute_difference))

print("=" * 68)
print("BILATERAL UPPER-THIGH ASYMMETRY")
print("=" * 68)
print(f"Matched sections:              {len(rows)}")
print(f"Mean absolute difference:      {absolute_difference.mean():.2f} cm")
print(f"Maximum absolute difference:   {absolute_difference[max_diff]:.2f} cm")
print(f"Mean relative asymmetry:       {asymmetry_percent.mean():.2f}%")
print(f"Maximum relative asymmetry:    {asymmetry_percent.max():.2f}%")

print("\nMAXIMUM SAMPLED CIRCUMFERENCE")
print(
    f"+X: {positive[positive_max]:.2f} cm "
    f"at {y[positive_max]:.2f} cm relative to hip landmark"
)
print(
    f"-X: {negative[negative_max]:.2f} cm "
    f"at {y[negative_max]:.2f} cm relative to hip landmark"
)

print("\nLARGEST BILATERAL DIFFERENCE")
print(f"Height offset: {y[max_diff]:.2f} cm")
print(f"+X circumference: {positive[max_diff]:.2f} cm")
print(f"-X circumference: {negative[max_diff]:.2f} cm")
print(f"Difference: {difference[max_diff]:+.2f} cm")

print("\nPROFILE CHECK")
print(f"+X monotonic decreasing: {np.all(np.diff(positive) < 0)}")
print(f"-X monotonic decreasing: {np.all(np.diff(negative) < 0)}")
print(
    "Maximum is at first tracked section: "
    f"+X={positive_max == 0}, -X={negative_max == 0}"
)

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

axes[0].plot(y, positive, label="+X thigh")
axes[0].plot(y, negative, label="-X thigh")
axes[0].set_ylabel("Circumference (cm)")
axes[0].set_title("Bilateral upper-thigh circumference")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(y, difference, label="Signed difference")
axes[1].axhline(0, linewidth=1)
axes[1].set_xlabel("Vertical offset from hip landmark (cm)")
axes[1].set_ylabel("+X minus -X (cm)")
axes[1].set_title("Bilateral circumference difference")
axes[1].legend()
axes[1].grid(alpha=0.3)

# Display the scan from upper thigh toward lower thigh.
axes[1].invert_xaxis()
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")

print(f"\nSaved: {OUT_CSV}")
print(f"Saved: {OUT_PNG}")
print("=" * 68)

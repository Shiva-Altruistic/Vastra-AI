# Stage 18 — Physical vs AI Measurement Validation

Generated: 2026-11-05T21:19:23.881573+00:00

## 1. Validation overview

- Evaluation subjects: 1
- Matched comparisons: 6
- Provisional measurements: 2
- Physical readings: three repeated readings per body part and side; median used.

## 2. Matched measurement results

| Measurement | Side | Physical (cm) | AI (cm) | Absolute error (cm) | Error (%) |
|---|---|---:|---:|---:|---:|
| upper_arm | right | 31.6 | 32.095 | 0.495 | 1.567 |
| upper_arm | left | 31.1 | 32.352 | 1.252 | 4.025 |
| forearm | right | 27.4 | 22.811 | 4.589 | 16.749 |
| forearm | left | 26.9 | 22.716 | 4.184 | 15.555 |
| calf | right | 37.6 | 37.995 | 0.395 | 1.051 |
| calf | left | 37.2 | 38.085 | 0.885 | 2.38 |

## 3. Measurement definitions

| Measurement | Physical reference | AI selection |
|---|---|---|
| Upper arm | Upper-arm midpoint | Shoulder-to-elbow axis midpoint |
| Forearm | Forearm midpoint | Elbow-to-wrist axis midpoint |
| Calf | Maximum calf circumference | Maximum AI girth within fractions 0.20–0.80 |

Forearm maximum girth is retained as a separate AI output and is not
compared with the physical midpoint readings.

## 4. Aggregate results

- Mean absolute error (MAE): **1.967 cm**
- Mean percentage error: **6.888%**

These are preliminary results for one subject, not population-level
accuracy estimates.

## 5. Provisional thigh predictions

| AI contour | AI perimeter (cm) | Status |
|---|---:|---|
| positive_x | 64.439 | PROVISIONAL_NOT_SCORED |
| negative_x | 64.788 | PROVISIONAL_NOT_SCORED |

Thigh predictions are excluded from all accuracy metrics because
anatomical side mapping and exact measurement-level correspondence
have not been established.

## 6. Software regression testing

- Regression tests: 9/9 passed.
- Forearm comparison uses midpoint girth.
- Calf comparison uses maximum observed girth.
- Thigh predictions remain excluded from matched metrics.
- CSV and JSON summary values agree.

## 7. Limitations

- Only one subject has been evaluated.
- Physical readings are user-supplied and not independently authenticated.
- Anatomical location correspondence is based on the documented measurement protocol.
- Calf maximum location correspondence still requires direct anatomical confirmation.
- Forearm maximum girth is not compared against physical midpoint readings.
- Thigh side mapping and anatomical level matching remain unconfirmed.
- Global height calibration does not correct local geometry errors.
- This comparison does not establish population-level accuracy.
- A low error on this single subject does not establish generalization.
- The upper-arm shoulder-adjacent contour rejection remains intentional;
  those rejected sections are not treated as valid circumference measurements.
- Physical measurements and anatomical landmarks require further
  independent review before production accuracy claims.

## 8. Stage 18 conclusion

**Software comparison and regression checks: passed.**

The corrected comparison pipeline is suitable for continued development
and further validation. It is not yet evidence of production-grade
body-measurement accuracy.

### Stage 18 status

- 18A — Initial comparison and schema correction: complete.
- 18B — Upper-arm contour rejection diagnosis: complete.
- 18C — Shoulder-adjacent contour exclusion decision: complete.
- 18D — Anatomical comparison definitions corrected: complete.
- 18E — Regression testing: passed (9/9).
- 18F — Final validation report: generated.

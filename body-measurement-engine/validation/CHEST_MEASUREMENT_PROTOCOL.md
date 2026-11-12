# Chest Circumference Validation Protocol

## Objective
Compare chest circumference extracted from SAM 3D Body geometry
against an actual tape-measured chest circumference.

## Image capture
- Capture one person at a time.
- Use a front-facing, full-body image.
- Keep the camera approximately level with the subject.
- Ensure the complete torso and shoulders are visible.
- Subject should stand naturally with arms relaxed.
- Avoid heavily oversized clothing and objects obscuring the torso.
- Record clothing and reconstruction limitations.

## Tape measurement
- Subject stands upright and relaxed.
- Keep arms relaxed.
- Place the measuring tape around the chest at the agreed anatomical
  chest level.
- Keep the tape horizontal and snug without compressing soft tissue.
- Record the measurement in centimetres.
- Take three readings and record their average.
- Use the same anatomical landmark and protocol for every subject.

## Required data
- subject_id
- predicted_cm
- reference_cm
- height_cm
- measurement_protocol
- image_view
- pose
- clothing
- reconstruction_notes

## Data integrity
- reference_cm must be an actual tape measurement.
- Never use an illustrative or estimated value as ground truth.
- Do not enter zero for missing measurements; leave the field blank.
- Use the actual subject height for mesh scale calibration.
- Keep the original prediction unchanged during validation.
- Each subject must have a unique subject_id.

## Evaluation
Evaluate only rows with valid predicted_cm and reference_cm.
Report MAE, bias, RMSE, MAPE, and maximum absolute error.
A five-person evaluation is preliminary, not clinical validation.

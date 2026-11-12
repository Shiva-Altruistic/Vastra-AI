# Physical Measurement Protocol — Version 1.0

## Purpose

This document defines how to collect physical reference measurements corresponding
to the current SAM 3D Body geometry predictions.

These are project-specific geometric protocols. They are not claimed to be
standardized clinical or anthropometric protocols.

## General collection conditions

1. Use the same subject and body state as the photograph used for reconstruction.
2. Record the subject's independently measured standing height.
3. Use fitted clothing that does not obscure the measurement location.
4. Keep the subject standing in a relaxed, neutral posture.
5. Use a flexible, non-stretch measuring tape.
6. Keep the tape level and perpendicular to the local limb axis.
7. Apply tape contact without compressing soft tissue.
8. Remove and reposition the tape between repeat readings.
9. Collect three independent readings for each measurement.
10. Record the exact landmark and any difficulty locating it.

Do not average readings manually. The quality-control utility calculates the
median and repeatability statistics.

## 1. Upper thigh — right and left

Measurement types:
- upper_thigh_right
- upper_thigh_left

Protocol ID: THIGH-GEO-01

Geometric definition:
Thigh perimeter at 10.3 cm below the hip landmark along the mesh vertical scan axis.

Physical placement:
1. Identify and mark the physical hip reference corresponding to the hip landmark
   used by the reconstruction.
2. Measure 10.3 cm vertically downward from that reference.
3. Mark the resulting level on the right thigh or left thigh.
4. Place the tape around the thigh at that level.
5. Keep the tape perpendicular to the local thigh axis.
6. Record three readings separately.

Record:
- Side
- Hip reference used
- Confirmation of the 10.3 cm vertical offset
- Any difficulty locating the corresponding hip reference

Important:
Do not substitute a visually estimated upper-thigh location. The physical
reference must correspond to the mesh hip landmark and its vertical offset.

## 2. Upper arm midpoint — right and left

Measurement types:
- upper_arm_midpoint_right
- upper_arm_midpoint_left

Protocol ID: ARM-GEO-01

Geometric definition:
Upper-arm cross-section at 50 percent of shoulder-to-elbow keypoint distance.

Physical placement:
1. Mark the shoulder landmark.
2. Mark the elbow landmark.
3. Measure the distance between the landmarks.
4. Locate the midpoint at 50 percent of that distance.
5. Mark the midpoint on the upper arm.
6. Measure circumference at that level.
7. Keep the arm relaxed and hanging naturally.
8. Repeat independently three times.

Record:
- Side
- Shoulder landmark used
- Elbow landmark used
- Shoulder-to-elbow distance
- Confirmation of midpoint placement

## 3. Forearm midpoint — right and left

Measurement types:
- forearm_midpoint_right
- forearm_midpoint_left

Protocol ID: FOREARM-GEO-01

Geometric definition:
Forearm cross-section at 50 percent of elbow-to-wrist-proxy keypoint distance.

Physical placement:
1. Mark the physical elbow reference.
2. Identify the physical wrist reference corresponding to the model's wrist proxy.
3. Record exactly which physical wrist landmark was used.
4. Measure the distance between the elbow and wrist references.
5. Locate the midpoint at 50 percent of that distance.
6. Mark the midpoint and measure circumference.
7. Keep the arm relaxed.
8. Repeat independently three times.

Important:
The model uses a wrist-proxy landmark. Do not assume that the proxy and the
physical wrist crease are identical. Their correspondence must be documented
before treating this measurement as directly comparable.

Record:
- Side
- Elbow landmark
- Physical wrist reference
- Model wrist-proxy correspondence notes
- Elbow-to-wrist distance
- Midpoint location

## 4. Maximum calf — right and left

Measurement types:
- calf_maximum_right
- calf_maximum_left

Protocol ID: CALF-GEO-01

Geometric definition:
Maximum observed calf perimeter between 20 and 80 percent of the knee-to-ankle
axis.

Physical placement:
1. Mark the knee reference.
2. Mark the ankle reference.
3. Identify the region between 20 and 80 percent of the knee-to-ankle distance.
4. Sweep the tape through this region to identify the maximum circumference.
5. Record the circumference and its position along the knee-to-ankle axis.
6. Repeat the maximum-location search for each independent reading.

Record:
- Side
- Knee reference
- Ankle reference
- Knee-to-ankle distance
- Maximum circumference
- Location of maximum circumference as a distance from the knee
- Location as a percentage of knee-to-ankle distance

Important:
Do not measure at an arbitrary visual calf midpoint. The physical measurement
must represent the maximum circumference within the same search region.

## 5. Hip region perimeter

Measurement type: hip_region_perimeter

Protocol ID: HIP-GEO-01

Geometric definition:
Perimeter at the automatically selected pelvis cross-section.

Status: NOT_COMPARABLE_YET

Physical reference requirement:
The exact selected mesh plane must be mapped to a physical body level and marked.
A conventional hip circumference must not be substituted.

Do not use this measurement for accuracy claims until the plane correspondence
has been established.

## 6. Waist region perimeter

Measurement type: waist_region_perimeter

Protocol ID: WAIST-GEO-01

Geometric definition:
Minimum perimeter candidate in the waist search region.

Status: NOT_COMPARABLE_YET

Physical reference requirement:
The exact selected mesh plane must be mapped to a physical body level and marked.
A conventional waist circumference must not be substituted.

Do not use this measurement for accuracy claims until the plane correspondence
has been established.

## Repeat-reading quality control

For each physical measurement, collect:
- repeat_1_cm
- repeat_2_cm
- repeat_3_cm

The quality-control utility calculates:
- Median
- Minimum and maximum
- Reading range
- Sample standard deviation
- Coefficient of variation

The current default thresholds are provisional engineering screening thresholds.
A passed repeatability check does not prove anatomical correspondence or
measurement accuracy.

## Height calibration requirement

The current geometric predictions were generated using an assumed height of
175 cm, with height_verified=false.

Before comparing predictions with physical references:
1. Measure the subject's standing height independently.
2. Record the measured value.
3. Mark height_verified=true only after independent verification.
4. Rerun the measurement engine using the verified height.
5. Regenerate predictions for the same subject.
6. Preserve the physical reference readings when updating the validation dataset.

Never compare tape measurements against predictions that use an unverified
height calibration and present the result as validated accuracy.

## Approval status

A measurement may only be considered eligible for accuracy evaluation after:
- The physical location is unambiguously defined.
- The model landmark corresponds to the physical landmark.
- The measurement protocol is followed.
- Repeat readings pass the configured quality checks.
- Height calibration is verified.
- The protocol is reviewed and approved for comparability.

A passing software audit alone does not approve a measurement protocol.

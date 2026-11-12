#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/c/Users/karet/sam3d-project"
OUTPUT="$ROOT/vastra_mica_mhr_assets.zip"

FILES=(
  "mica_head_surface_cut_candidate_v2.npz"
  "person4_mhr_skinning.npz"
  "ordered_seam_correspondence.npz"
  "vastra.npz"
  "full_face_triangle_mask.npy"
)

FOUND=()

echo "Searching for MICA-MHR integration assets..."

for filename in "${FILES[@]}"; do
    path=$(find "$ROOT" -type f -name "$filename" -print -quit)

    if [[ -z "$path" ]]; then
        echo "MISSING: $filename"
        exit 1
    fi

    echo "FOUND: $path"
    FOUND+=("$path")
done

# Include the coordinate report if it exists.
REPORT=$(find "$ROOT" -type f \
    -name "coordinate_transform_report.json" -print -quit)

if [[ -n "$REPORT" ]]; then
    echo "FOUND: $REPORT"
    FOUND+=("$REPORT")
fi

rm -f "$OUTPUT"

cd "$ROOT"

RELATIVE_FILES=()

for file in "${FOUND[@]}"; do
    RELATIVE_FILES+=("${file#"$ROOT"/}")
done

zip -q "$OUTPUT" "${RELATIVE_FILES[@]}"

echo
echo "========== ZIP CREATED =========="
echo "$OUTPUT"
ls -lh "$OUTPUT"
echo
echo "========== ZIP CONTENTS =========="
unzip -l "$OUTPUT"

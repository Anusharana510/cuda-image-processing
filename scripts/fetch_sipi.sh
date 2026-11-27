#!/usr/bin/env bash
# Downloads USC-SIPI image volumes (TIFF) and converts them to PGM.
#
# Usage: scripts/fetch_sipi.sh [OUT_DIR] [VOLUMES...]
#   OUT_DIR defaults to data/input; VOLUMES default to "textures misc aerials"
#   (~140 real images, 256x256 up to 2250x2250).
#
# Conversion uses ImageMagick if available, otherwise Python + Pillow.
# The script is best-effort: if the download or conversion fails it exits
# non-zero and run.sh falls back to synthetic images only.
set -euo pipefail

OUT_DIR="${1:-data/input}"
shift || true
VOLUMES=("${@:-textures misc aerials}")
read -r -a VOLUMES <<< "${VOLUMES[*]}"
BASE_URL="https://sipi.usc.edu/database"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

mkdir -p "${OUT_DIR}"

convert_one() {
  local src="$1" dst="$2"
  if command -v convert > /dev/null 2>&1; then
    convert "${src}" -colorspace Gray -depth 8 "${dst}"
  else
    python3 - "${src}" "${dst}" <<'PY'
import sys
from PIL import Image
Image.open(sys.argv[1]).convert("L").save(sys.argv[2])
PY
  fi
}

if ! command -v convert > /dev/null 2>&1 && \
   ! python3 -c "import PIL" > /dev/null 2>&1; then
  echo "Neither ImageMagick nor Pillow found; trying 'pip install --user pillow'"
  python3 -m pip install --user --quiet pillow || {
    echo "Cannot convert TIFF files; skipping SIPI download." >&2
    exit 1
  }
fi

count=0
for volume in "${VOLUMES[@]}"; do
  archive="${TMP_DIR}/${volume}.tar.gz"
  echo "Downloading SIPI volume '${volume}'..."
  curl -fsSL --retry 2 -o "${archive}" "${BASE_URL}/${volume}.tar.gz"
  extract_dir="${TMP_DIR}/extract_${volume}"
  mkdir -p "${extract_dir}"
  tar -xzf "${archive}" -C "${extract_dir}"
  while IFS= read -r -d '' tiff; do
    name="sipi_${volume}_$(basename "${tiff%.*}")"
    convert_one "${tiff}" "${OUT_DIR}/${name}.pgm"
    count=$((count + 1))
  done < <(find "${extract_dir}" -type f \( -iname '*.tif' -o -iname '*.tiff' \) -print0)
done
echo "Converted ${count} SIPI images into ${OUT_DIR}"

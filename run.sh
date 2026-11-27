#!/usr/bin/env bash
# End-to-end run: build, prepare data, process the whole batch on the GPU,
# compare stream counts, and produce proof-of-execution artifacts in output/.
#
# Usage: ./run.sh            (extra args are passed to the main run, e.g.
#        ./run.sh --blur 3)
set -euo pipefail
cd "$(dirname "$0")"

INPUT=data/input
OUTPUT=output
BIN=bin/batch_image_pipeline

echo "== Build =="
make build

echo "== Data =="
if ! ls "${INPUT}"/*.pgm > /dev/null 2>&1; then
  python3 scripts/generate_synthetic.py --out "${INPUT}" --count 200
  bash scripts/fetch_sipi.sh "${INPUT}" || \
    echo "SIPI download unavailable; continuing with synthetic images only."
fi
echo "Input images: $(ls "${INPUT}" | wc -l)"

mkdir -p "${OUTPUT}"
LOG="${OUTPUT}/run_console.log"

{
  echo "== Run started $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname) =="
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

  echo
  echo "== Main run: all images, 4 streams, CPU verification of 10 =="
  "./${BIN}" --input "${INPUT}" --output "${OUTPUT}" --streams 4 --blur 5 \
    --edge-threshold 64 --verify 10 "$@"

  echo
  echo "== Stream scaling experiment (outputs discarded) =="
  for streams in 1 2 4 8; do
    echo "-- streams=${streams}"
    "./${BIN}" --input "${INPUT}" --output /tmp/gpu_batch_scaling \
      --streams "${streams}" | grep -E "GPU processed" || true
  done
} 2>&1 | tee "${LOG}"

echo "== Proof artifacts =="
python3 scripts/make_contact_sheet.py --input "${INPUT}" --output "${OUTPUT}" \
  --rows 8 --sheet "${OUTPUT}/contact_sheet.png"
echo "Console log:   ${LOG}"
echo "Per-image CSV: ${OUTPUT}/run_log.csv ($(($(wc -l < "${OUTPUT}/run_log.csv") - 1)) rows)"
echo "Images:        ${OUTPUT}/equalized/, ${OUTPUT}/edges/"

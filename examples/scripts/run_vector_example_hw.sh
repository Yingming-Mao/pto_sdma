#!/usr/bin/env bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
KERNELS_DIR="$PROJECT_ROOT/examples/tensormap_and_ringbuffer/vector_example/kernels"
GOLDEN_PATH="$PROJECT_ROOT/examples/tensormap_and_ringbuffer/vector_example/golden.py"
MAX_RETRIES=3
DEVICE="${1:-0}"
DELAY_SECONDS=2

log() {
  echo "[SMOKE] $*"
}

get_device_count() {
  local npu_info
  npu_info="$(timeout 10 npu-smi info -l 2>/dev/null || true)"
  awk '/Total Count/ {print $4; exit}' <<<"$npu_info"
}

run_once() {
  local attempt=$1
  log "Attempt ${attempt}/${MAX_RETRIES}: run_example.py -d ${DEVICE}"
  (
    set -o pipefail
    cd "$PROJECT_ROOT"
    source /usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash >/dev/null 2>&1 || true
    source /usr/local/Ascend/driver/bin/setenv.bash >/dev/null 2>&1 || true
    python3 examples/scripts/run_example.py \
      -k "$KERNELS_DIR" \
      -g "$GOLDEN_PATH" \
      -p a2a3 \
      -d "$DEVICE"
  ) | tee "$PROJECT_ROOT/.run_example_smoke.log"
}

if [[ ! -f "$GOLDEN_PATH" ]]; then
  log "Golden file not found: $GOLDEN_PATH"
  exit 1
fi

if ! command -v npu-smi >/dev/null 2>&1; then
  log "npu-smi not found; cannot verify NPU availability."
  exit 1
fi

DEVICE_COUNT="$(get_device_count)"
if [[ -z "${DEVICE_COUNT}" || "${DEVICE_COUNT}" -le 0 ]]; then
  log "Unable to read NPU list from npu-smi; continuing and let runtime decide device."
  DEVICE_COUNT=unknown
else
  log "Detected ${DEVICE_COUNT} NPU(s) from npu-smi."
fi

if [[ "${DEVICE}" == "auto" ]]; then
  log "Device set to auto: using device 0"
  DEVICE=0
fi

log "Using project root: $PROJECT_ROOT"
log "Target device: $DEVICE"
log "Expect TEST PASSED in output; retries=$MAX_RETRIES"

for attempt in $(seq 1 "$MAX_RETRIES"); do
  if run_once "$attempt"; then
    log "Smoke test PASSED"
    exit 0
  fi
  log "Attempt $attempt failed, waiting ${DELAY_SECONDS}s before retry"
  sleep "$DELAY_SECONDS"
done

log "Smoke test FAILED after ${MAX_RETRIES} attempts"
log "Last log: $PROJECT_ROOT/.run_example_smoke.log"
exit 1

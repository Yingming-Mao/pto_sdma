#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source /usr/local/Ascend/cann-9.0.0-beta.1/set_env.sh

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="outputs/bgemm_trigger_compare_${STAMP}.log"

run_case() {
  local label="$1"
  shift

  echo "== ${label} =="
  "$@"
}

{
  run_case "BGEMM OFF" env \
    PTO_ENABLE_SDMA_PREFETCH=0 \
    python examples/scripts/run_example.py \
      -k examples/tensormap_and_ringbuffer/bgemm/kernels \
      -g examples/tensormap_and_ringbuffer/bgemm/golden.py \
      -d 1 -p a2a3 --enable-profiling --log-level info

  run_case "BGEMM ON" env \
    PTO_ENABLE_SDMA_PREFETCH=1 \
    python examples/scripts/run_example.py \
      -k examples/tensormap_and_ringbuffer/bgemm/kernels \
      -g examples/tensormap_and_ringbuffer/bgemm/golden.py \
      -d 1 -p a2a3 --enable-profiling --log-level info

  run_case "BGEMM ON TRIGGER4" env \
    PTO_ENABLE_SDMA_PREFETCH=1 \
    PTO_SDMA_PREFETCH_READY_THRESHOLD=4 \
    python examples/scripts/run_example.py \
      -k examples/tensormap_and_ringbuffer/bgemm/kernels \
      -g examples/tensormap_and_ringbuffer/bgemm/golden.py \
      -d 1 -p a2a3 --enable-profiling --log-level info
} > "$LOG_PATH" 2>&1

echo "$LOG_PATH"

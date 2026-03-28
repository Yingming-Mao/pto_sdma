#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  cat <<'EOF'
Usage: tools/run_compare_tensormap_two_dirs.sh <left_dir> <right_dir> [extra run_example args...]

Examples:
  tools/run_compare_tensormap_two_dirs.sh /tmp/simpler-PTO-left-HEAD1 /tmp/simpler-PTO-right-HEAD
  tools/run_compare_tensormap_two_dirs.sh /tmp/simpler-PTO-left-HEAD1 /tmp/simpler-PTO-right-HEAD --log-level debug

Defaults used:
  kernels: examples/tensormap_and_ringbuffer/vector_example/kernels
  golden:  examples/tensormap_and_ringbuffer/vector_example/golden.py
  platform: a2a3
  device:   0
  args:     --all --enable-profiling
EOF
  exit 1
fi

LEFT_DIR=$1
RIGHT_DIR=$2
shift 2

KERNELS="examples/tensormap_and_ringbuffer/vector_example/kernels"
GOLDEN="examples/tensormap_and_ringbuffer/vector_example/golden.py"
PLATFORM="a2a3"
DEVICE="0"

"$(dirname "$0")/run_compare_two_dirs.sh" \
  "$LEFT_DIR" \
  "$RIGHT_DIR" \
  "$KERNELS" \
  "$GOLDEN" \
  -p "$PLATFORM" \
  -d "$DEVICE" \
  --all \
  --enable-profiling \
  "$@"

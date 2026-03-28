#!/usr/bin/env bash
set -euo pipefail

ensure_ascend_env() {
  local ascend_home="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-8.5.0}"
  export ASCEND_HOME_PATH="$ascend_home"

  if [[ ! -d "$ASCEND_HOME_PATH" ]]; then
    echo "ERROR: ASCEND_HOME_PATH does not exist: $ASCEND_HOME_PATH"
    echo "Set ASCEND_HOME_PATH to your Ascend CANN installation root."
    exit 2
  fi

  local set_env_script="$ASCEND_HOME_PATH/set_env.sh"
  if [[ -f "$set_env_script" ]]; then
    # shellcheck disable=SC1090
    source "$set_env_script"
  else
    echo "WARN: set_env.sh not found at $set_env_script, skip sourcing."
  fi

  local ascend_hal="$ASCEND_HOME_PATH/x86_64-linux/include/driver/ascend_hal.h"
  if [[ ! -f "$ascend_hal" ]]; then
    echo "ERROR: ascend_hal.h not found: $ascend_hal"
    echo "Please check your Ascend SDK installation and ASCEND_HOME_PATH."
    exit 2
  fi

  echo "[ASCEND] ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
}

if [[ $# -lt 4 ]]; then
  cat <<'EOF'
Usage: tools/run_compare_two_dirs.sh <left_dir> <right_dir> <kernels> <golden> [extra args...]

Examples:
  tools/run_compare_two_dirs.sh \
    /path/to/sim_before /path/to/sim_after \
    examples/host_build_graph/vector_example/kernels \
    examples/host_build_graph/vector_example/golden.py \
    -p a2a3 -d 0 --all --enable-profiling
EOF
  exit 1
fi

LEFT_DIR=$1
RIGHT_DIR=$2
KERNELS=$3
GOLDEN=$4
shift 4

ensure_ascend_env

if [[ ! -d "$LEFT_DIR" || ! -d "$RIGHT_DIR" ]]; then
  echo "Both left_dir and right_dir must be existing directories."
  exit 2
fi

python3 "$(dirname "$0")/compare_runs.py" \
  --left "$LEFT_DIR" \
  --right "$RIGHT_DIR" \
  -k "$KERNELS" \
  -g "$GOLDEN" \
  "$@"

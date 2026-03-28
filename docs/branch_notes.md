# Branch Notes (Tracking for PTO experiments)

Last updated: 2026-03-24

## Baseline branch for a stable/compilable state

- Branch: `baseline-no-doublebuffer`
- Commit: `658e12b`
- Purpose: Keep a stable, compile-first snapshot for tensormap_and_ringbuffer without double-buffer optimization work.
- Included fixes:
  - `src/runtime/tensormap_and_ringbuffer/runtime/pto_runtime2_types.h`
    - AICore/AICPU/Host `PTO2_SPIN_PAUSE` macro compatibility fix.
  - `src/platform/a2a3/host/CMakeLists.txt`
    - include path fallback for `ascend_hal.h` (`x86_64` / `aarch64` driver include dirs).

## Double-buffer experiment branch

- Branch name: `backup/prefetch-current`
- Purpose: Validate and keep `prefetch + two-slot payload` changes for sharing.
- Current working tree state (during this session) includes AICPU double-buffer edits in:
  - [src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp)
- Dedicated backup branch created before further edits in this session.
- Recommended branch baseline snapshot:
  - `git checkout baseline-no-doublebuffer`

## Other notable files changed in current working tree (not committed on this branch)

The following files remain modified locally and are outside the baseline commit above:
- `ci.sh`
- `examples/scripts/code_runner.py`
- `examples/scripts/hccl_bindings.py`
- `examples/scripts/hccl_helper/hccl_helper.cpp`
- `examples/scripts/multi_card_code_runner.py`
- `examples/scripts/multi_card_run_example.py`
- `python/kernel_compiler.py`
- `src/platform/a2a3/host/device_runner.cpp`
- `src/runtime/host_build_graph/aicore/aicore_executor.cpp`
- `src/runtime/tensormap_and_ringbuffer/aicore/aicore_executor.cpp`
- `src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp`
- `src/runtime/tensormap_and_ringbuffer/runtime/pto_orchestrator.cpp`
- `tools/README.md`

And additional untracked tool/docs files you may see in local status:
- `tools/compare_runs.py`
- `tools/run_compare_two_dirs.sh`
- `tools/run_compare_tensormap_two_dirs.sh`
- `tools/run_compare_tensormap_repeat.py`
- `examples/scripts/bench_dispatch_stress.py`
- `examples/scripts/dispatch_stress/`
- `examples/scripts/run_dispatch_stress_hw.sh`
- `examples/scripts/run_vector_example_hw.sh`
- `examples/tensormap_and_ringbuffer/dispatch_stress/`

## Quick branch commands

- Create a new working branch:
  - `git checkout -b <new-branch>`
- Return to baseline:
  - `git checkout baseline-no-doublebuffer`
- Compare against main branch:
  - `git log --oneline --decorate --graph --all --max-count=20`
- Record future baseline bump by updating this file and committing it.

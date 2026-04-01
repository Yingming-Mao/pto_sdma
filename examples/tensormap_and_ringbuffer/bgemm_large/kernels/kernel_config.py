"""
Kernel configuration for a larger BGEMM (tensormap_and_ringbuffer Runtime).

Reuses the same AIC/AIV kernels as bgemm, but with a larger orchestration graph.
"""

from pathlib import Path

_KERNELS_ROOT = Path(__file__).parent
_BASE_BGEMM_ROOT = _KERNELS_ROOT.parent.parent / "bgemm" / "kernels"

ORCHESTRATION = {
    "source": str(_KERNELS_ROOT / "orchestration" / "bgemm_orch.cpp"),
    "function_name": "aicpu_orchestration_entry",
}

KERNELS = [
    {
        "func_id": 0,
        "name": "GEMM",
        "source": str(_BASE_BGEMM_ROOT / "aic" / "kernel_gemm_tile.cpp"),
        "core_type": "aic",
    },
    {
        "func_id": 1,
        "name": "ADD",
        "source": str(_BASE_BGEMM_ROOT / "aiv" / "kernel_tile_add.cpp"),
        "core_type": "aiv",
    },
]

RUNTIME_CONFIG = {
    "runtime": "tensormap_and_ringbuffer",
    "aicpu_thread_num": 4,
    "block_dim": 3,
}

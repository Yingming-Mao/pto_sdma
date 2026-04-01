"""Golden script for dispatch-stress microbenchmark."""

import ctypes
import torch

__outputs__ = ["f"]
ALL_CASES = {
    "Small": {"task_count": 256},
    "Medium": {"task_count": 1024},
    "Large": {"task_count": 4096},
}
DEFAULT_CASE = "Medium"

RTOL = 1e-5
ATOL = 1e-5

# Tile and task config (must match orchestration source)
TILE_ELEMS = 128 * 128
TASK_COUNT = 1024


def generate_inputs(params: dict) -> list:
    task_count = int(params.get("task_count", TASK_COUNT))
    a = torch.full((TILE_ELEMS,), 2.0, dtype=torch.float32)
    b = torch.full((TILE_ELEMS,), 3.0, dtype=torch.float32)
    f = torch.zeros((task_count * TILE_ELEMS,), dtype=torch.float32)

    return [
        ("a", a),
        ("b", b),
        ("f", f),
        ("size_a", ctypes.c_int64(a.numel() * a.element_size())),
        ("size_b", ctypes.c_int64(b.numel() * b.element_size())),
        ("size_f", ctypes.c_int64(f.numel() * f.element_size())),
        ("task_count", ctypes.c_int64(task_count)),
    ]


def compute_golden(tensors: dict, params: dict) -> None:
    a = torch.as_tensor(tensors["a"])
    b = torch.as_tensor(tensors["b"])
    f = tensors["f"]
    task_count = int(params.get("task_count", TASK_COUNT))
    for i in range(task_count):
        out_start = i * a.numel()
        out_end = out_start + a.numel()
        f[out_start:out_end] = a + b

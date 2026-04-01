#!/usr/bin/env python3
"""
Run a PTO example repeatedly in a single Python process.

The script compiles once, initializes a single Runtime once, and then launches
it repeatedly. This isolates steady-state launch behavior from Python
subprocess startup, rebuild, and per-run runtime initialization noise.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PYTHON_DIR = PROJECT_ROOT / "python"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if PYTHON_DIR.exists() and str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from bindings import bind_host_binary, launch_runtime, set_device
from code_runner import (
    _kernel_config_runtime_env,
    _temporary_env,
    _to_torch,
    create_code_runner,
    create_compiler,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a PTO example in-process")
    parser.add_argument("-k", "--kernels", required=True, help="Path to kernels directory")
    parser.add_argument("-g", "--golden", required=True, help="Path to golden.py")
    parser.add_argument("-d", "--device", type=int, default=0, help="Device id")
    parser.add_argument("-p", "--platform", default="a2a3", choices=["a2a3", "a2a3sim"])
    parser.add_argument("--case", type=str, default=None, help="Case name from golden.py")
    parser.add_argument("--runs", type=int, default=10, help="Measured runs")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup runs")
    parser.add_argument("--enable-profiling", action="store_true", help="Collect perf_swimlane JSON")
    parser.add_argument(
        "--reuse-inputs",
        action="store_true",
        default=True,
        help="Reuse the same generated input values across iterations",
    )
    parser.add_argument(
        "--fresh-inputs",
        dest="reuse_inputs",
        action="store_false",
        help="Regenerate random inputs every iteration",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip compute_golden and output comparison",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["error", "warn", "info", "debug"],
        help="Logging level",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON path. Default: outputs/bench_runtime_repeat_<timestamp>.json",
    )
    return parser.parse_args()


def configure_logging(level_name: str) -> None:
    level_map = {
        "error": logging.ERROR,
        "warn": logging.WARNING,
        "info": logging.INFO,
        "debug": logging.DEBUG,
    }
    logging.basicConfig(
        level=level_map[level_name],
        format="[%(levelname)s] %(message)s",
        force=True,
    )
    os.environ["PTO_LOG_LEVEL"] = level_name


def clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, ctypes._SimpleCData):
        return type(value)(value.value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.copy()
    except ImportError:
        pass
    return value


def clone_generated_inputs(items: Iterable[Tuple[str, Any]]) -> List[Tuple[str, Any]]:
    return [(name, clone_value(value)) for name, value in items]


def load_new_perf_json(before: set[str], outputs_dir: Path) -> Optional[Path]:
    after = {p.name: p for p in outputs_dir.glob("perf_swimlane_*.json")}
    added = [path for name, path in after.items() if name not in before]
    if not added:
        return None
    return max(added, key=lambda p: p.stat().st_mtime)


def parse_perf_json(path: Optional[Path]) -> Dict[str, Optional[float]]:
    if path is None or not path.exists():
        return {
            "perf_wall_us": None,
            "avg_exec_us": None,
            "avg_head_us": None,
            "avg_tail_us": None,
            "avg_lat_us": None,
            "task_count": None,
        }

    data = json.loads(path.read_text(encoding="utf-8"))
    tasks = data.get("tasks", [])
    if not tasks:
        return {
            "perf_wall_us": None,
            "avg_exec_us": None,
            "avg_head_us": None,
            "avg_tail_us": None,
            "avg_lat_us": None,
            "task_count": 0,
        }

    total_exec = sum(task["duration_us"] for task in tasks)
    total_head = sum(task["start_time_us"] - task["dispatch_time_us"] for task in tasks)
    total_tail = sum(task["finish_time_us"] - task["end_time_us"] for task in tasks)
    min_dispatch = min(task["dispatch_time_us"] for task in tasks)
    max_finish = max(task["finish_time_us"] for task in tasks)
    count = len(tasks)

    return {
        "perf_wall_us": max_finish - min_dispatch,
        "avg_exec_us": total_exec / count,
        "avg_head_us": total_head / count,
        "avg_tail_us": total_tail / count,
        "avg_lat_us": (total_exec + total_head + total_tail) / count,
        "task_count": count,
    }


def summarize(values: List[float]) -> Dict[str, float]:
    return {
        "mean": statistics.mean(values),
        "stdev": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def build_iteration_inputs(
    runner,
    params: Dict[str, Any],
    base_inputs: Optional[Any],
) -> Tuple[List[int], List[int], List[int], Dict[str, Any], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    if base_inputs is None:
        raw = runner._golden_module.generate_inputs(params)
    elif isinstance(base_inputs, list):
        raw = clone_generated_inputs(base_inputs)
    elif isinstance(base_inputs, dict):
        raw = {key: clone_value(value) for key, value in base_inputs.items()}
    else:
        raise TypeError(f"Unsupported cached input type: {type(base_inputs)}")

    if isinstance(raw, list):
        return runner._build_func_args_from_list(raw)

    tensors = {key: _to_torch(value) for key, value in raw.items()}
    func_args, arg_types, arg_sizes = runner._build_func_args(tensors)
    inputs, outputs = runner._identify_outputs(tensors)
    return func_args, arg_types, arg_sizes, tensors, inputs, outputs


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)

    kernels_dir = Path(args.kernels).resolve()
    golden_path = Path(args.golden).resolve()
    outputs_dir = Path("outputs").resolve()
    out_path = Path(args.out).resolve() if args.out else (
        outputs_dir / f"bench_runtime_repeat_{time.strftime('%Y%m%d_%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    compiler = create_compiler(kernels_dir=str(kernels_dir), platform=args.platform)
    artifacts = compiler.compile()

    runner = create_code_runner(
        kernels_dir=str(kernels_dir),
        golden_path=str(golden_path),
        device_id=args.device,
        platform=args.platform,
        enable_profiling=args.enable_profiling,
        case_name=args.case,
        compiled_artifacts=artifacts,
    )

    Runtime = bind_host_binary(artifacts["host_binary"])
    set_device(args.device)

    if len(runner.params_list) != 1:
        raise RuntimeError("bench_runtime_repeat.py expects exactly one case")

    params = runner.params_list[0]
    logger.info("Benchmark case: %s", params)
    if not args.reuse_inputs:
        raise RuntimeError("steady-state benchmark requires --reuse-inputs")

    logger.info(
        "Runs: warmup=%d measured=%d reuse_inputs=%s profiling=%s verify=%s",
        args.warmup,
        args.runs,
        args.reuse_inputs,
        args.enable_profiling,
        not args.skip_verify,
    )

    base_inputs = runner._golden_module.generate_inputs(params)
    (
        func_args,
        arg_types,
        arg_sizes,
        all_args,
        inputs,
        outputs,
    ) = build_iteration_inputs(runner, params, base_inputs)

    run_env = _kernel_config_runtime_env(runner._kernel_config, runner.kernels_dir)
    records: List[Dict[str, Any]] = []
    lifecycle: Dict[str, float] = {}

    set_device(args.device)
    runtime = Runtime()
    if args.enable_profiling:
        runtime.enable_profiling(True)

    init_start = time.perf_counter()
    with _temporary_env(run_env):
        runtime.initialize(
            artifacts["orch_so_binary"],
            artifacts["orch_func_name"],
            func_args,
            arg_types=arg_types,
            arg_sizes=arg_sizes,
            kernel_binaries=artifacts["kernel_binaries"],
        )
    init_end = time.perf_counter()
    lifecycle["initialize_ms"] = (init_end - init_start) * 1000.0

    golden_start = time.perf_counter()
    golden_outputs = None
    if not args.skip_verify:
        golden_outputs = {name: tensor.clone() for name, tensor in outputs.items()}
        golden_with_inputs = {**inputs, **golden_outputs}
        runner._golden_module.compute_golden(golden_with_inputs, params)
    golden_end = time.perf_counter()
    lifecycle["golden_ms"] = (golden_end - golden_start) * 1000.0

    total_iters = args.warmup + args.runs
    try:
        for iteration in range(1, total_iters + 1):
            stage = "warmup" if iteration <= args.warmup else "measured"
            record: Dict[str, Any] = {
                "iteration": iteration,
                "stage": stage,
                "status": "ok",
            }

            before_perf = {path.name for path in outputs_dir.glob("perf_swimlane_*.json")}
            launch_start = time.perf_counter()
            launch_runtime(
                runtime,
                aicpu_thread_num=runner.aicpu_thread_num,
                block_dim=runner.block_dim,
                device_id=args.device,
                aicpu_binary=artifacts["aicpu_binary"],
                aicore_binary=artifacts["aicore_binary"],
            )
            launch_end = time.perf_counter()

            perf_json = load_new_perf_json(before_perf, outputs_dir) if args.enable_profiling else None
            perf_metrics = parse_perf_json(perf_json)

            record.update(
                {
                    "launch_ms": (launch_end - launch_start) * 1000.0,
                    "total_ms": (launch_end - launch_start) * 1000.0,
                    "perf_json": str(perf_json.relative_to(Path.cwd())) if perf_json else None,
                    **perf_metrics,
                }
            )
            records.append(record)

            logger.info(
                "[%s %02d/%02d] launch=%.3fms perf_wall=%s",
                stage,
                iteration if stage == "warmup" else iteration - args.warmup,
                args.warmup if stage == "warmup" else args.runs,
                record["launch_ms"],
                "n/a" if record["perf_wall_us"] is None else f"{record['perf_wall_us']:.1f}us",
            )
    finally:
        finalize_start = time.perf_counter()
        runtime.finalize()
        finalize_end = time.perf_counter()
        lifecycle["finalize_ms"] = (finalize_end - finalize_start) * 1000.0

    compare_start = time.perf_counter()
    if not args.skip_verify:
        runner._compare_with_golden(outputs, golden_outputs)
    compare_end = time.perf_counter()
    lifecycle["compare_ms"] = (compare_end - compare_start) * 1000.0

    measured = [record for record in records if record["stage"] == "measured"]
    metrics_to_summarize = [
        "launch_ms",
        "total_ms",
        "perf_wall_us",
        "avg_exec_us",
        "avg_head_us",
        "avg_tail_us",
        "avg_lat_us",
    ]
    summary = {
        metric: summarize([record[metric] for record in measured if record[metric] is not None])
        for metric in metrics_to_summarize
        if any(record[metric] is not None for record in measured)
    }

    report = {
        "meta": {
            "kernels": str(kernels_dir),
            "golden": str(golden_path),
            "device": args.device,
            "platform": args.platform,
            "case": params["name"],
            "warmup": args.warmup,
            "runs": args.runs,
            "reuse_inputs": args.reuse_inputs,
            "mode": "steady_state",
            "enable_profiling": args.enable_profiling,
            "skip_verify": args.skip_verify,
        },
        "lifecycle": lifecycle,
        "records": records,
        "summary": summary,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    logger.info("Summary written to %s", out_path)
    logger.info(
        "Lifecycle: initialize=%.3fms finalize=%.3fms compare=%.3fms",
        lifecycle.get("initialize_ms", 0.0),
        lifecycle.get("finalize_ms", 0.0),
        lifecycle.get("compare_ms", 0.0),
    )
    for metric in ("launch_ms", "total_ms", "perf_wall_us", "avg_lat_us"):
        if metric in summary:
            stats = summary[metric]
            suffix = "ms" if metric.endswith("_ms") else "us"
            logger.info(
                "%s: mean=%.3f%s stdev=%.3f%s min=%.3f%s max=%.3f%s",
                metric,
                stats["mean"],
                suffix,
                stats["stdev"],
                suffix,
                stats["min"],
                suffix,
                stats["max"],
                suffix,
            )

    return 0


if __name__ == "__main__":
    sys.exit(main())

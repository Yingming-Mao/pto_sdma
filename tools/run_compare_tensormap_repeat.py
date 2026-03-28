#!/usr/bin/env python3
"""Repeat tensormap compare with warmup and aggregate stats."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import compare_runs as cr


def pct_delta(a: float, b: float) -> float:
    if a == 0:
        return 0.0 if b == 0 else float("inf")
    return (b - a) / a * 100.0


@dataclass
class Metrics:
    completed: float
    scheduler_total_us: float
    early_ready_us: float
    early_ready_pct: float
    scan_us: float
    scan_pct: float
    complete_us: float
    dispatch_us: float
    lock_wait_us: float
    lock_hold_us: float
    orch_total_us: float
    orch_lookup_cycle: float
    orch_insert_cycle: float
    orch_avg_task_us: float
    tm_overlap_checks: int
    tm_overlap_hits: int
    tm_overlap_hit_ratio: float

    @classmethod
    def from_run(cls, run: cr.RunResult) -> "Metrics":
        t = run.aggregate()
        return cls(
            completed=float(t["completed"]),
            scheduler_total_us=t["total_us"],
            early_ready_us=t["early_ready_us"],
            early_ready_pct=t["early_ready_pct"],
            scan_us=t["scan_us"],
            scan_pct=t["scan_pct"],
            complete_us=t["complete_us"],
            dispatch_us=t["dispatch_us"],
            lock_wait_us=t["lock_wait_us"],
            lock_hold_us=t["lock_hold_us"],
            orch_total_us=run.orch_total_us,
            orch_lookup_cycle=run.orch_lookup_cycle,
            orch_insert_cycle=run.orch_insert_cycle,
            orch_avg_task_us=run.orch_avg_task_us,
            tm_overlap_checks=run.tm_overlap_checks,
            tm_overlap_hits=run.tm_overlap_hits,
            tm_overlap_hit_ratio=run.tm_overlap_hit_ratio,
        )


METRIC_LABELS: Dict[str, tuple[str, int, bool]] = {
    "completed": ("tasks", 0, True),
    "scheduler_total_us": ("scheduler total(us)", 3, False),
    "early_ready_us": ("early_ready us", 3, False),
    "early_ready_pct": ("early_ready%", 2, False),
    "scan_us": ("scan us", 3, False),
    "scan_pct": ("scan%", 2, False),
    "complete_us": ("complete us", 3, False),
    "dispatch_us": ("dispatch us", 3, False),
    "lock_wait_us": ("lock wait us", 3, False),
    "lock_hold_us": ("lock hold us", 3, False),
    "orch_total_us": ("orch total(us)", 3, False),
    "orch_lookup_cycle": ("orch lookup+dep", 3, False),
    "orch_insert_cycle": ("orch tensormap_ins", 3, False),
    "orch_avg_task_us": ("orch avg/task us", 3, False),
    "tm_overlap_checks": ("overlap checks", 0, True),
    "tm_overlap_hits": ("overlap hits", 0, True),
    "tm_overlap_hit_ratio": ("overlap hit%", 2, False),
}


def run_one_pair(args: argparse.Namespace, iteration: int, out_root: Path):
    kernels = REPO_ROOT / "examples/tensormap_and_ringbuffer/vector_example/kernels"
    golden = REPO_ROOT / "examples/tensormap_and_ringbuffer/vector_example/golden.py"
    left_ws = cr.get_repo_root(args.left)
    right_ws = cr.get_repo_root(args.right)

    run_args = argparse.Namespace(
        case=None,
        all=True,
        enable_profiling=True,
        log_level=args.log_level,
        extra="",
        timeout=0,
        wait_log=args.wait_log,
        device=args.device,
        platform=args.platform,
    )

    left = cr.run_one(f"left#{iteration}", left_ws, kernels, golden, run_args, out_root / "left")
    right = cr.run_one(f"right#{iteration}", right_ws, kernels, golden, run_args, out_root / "right")
    left.threads = cr.parse_device_log(left.device_log, left)
    right.threads = cr.parse_device_log(right.device_log, right)
    return left, right


def stats(values: List[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.mean(values)
    stdev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, stdev


def format_value(value: float, precision: int, is_int: bool) -> str:
    if is_int:
        return f"{int(value):>12d}"
    return f"{value:>12.{precision}f}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Repeated tensormap comparison.")
    p.add_argument("left", help="Left workspace (baseline).")
    p.add_argument("right", help="Right workspace (candidate).")
    p.add_argument("-n", "--runs", type=int, default=20, help="Measured runs after warmup.")
    p.add_argument("-w", "--warmup", type=int, default=3, help="Warmup runs.")
    p.add_argument("-p", "--platform", default="a2a3", help="Platform for runs.")
    p.add_argument("-d", "--device", type=int, default=0, help="Device id for runs.")
    p.add_argument("--log-level", default="info", choices=["error", "warn", "info", "debug"], help="run_example log level.")
    p.add_argument("--wait-log", type=int, default=25, help="Seconds to wait for device log.")
    p.add_argument("--out-dir", default="outputs/compare_runs_repeat", help="Output root directory.")
    return p.parse_args()


def ensure_ascend_env() -> bool:
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-8.5.0")
    os.environ["ASCEND_HOME_PATH"] = ascend_home
    ascend_hal = Path(ascend_home) / "x86_64-linux/include/driver/ascend_hal.h"
    if not ascend_hal.exists():
        print(f"ERROR: ascend_hal.h not found: {ascend_hal}")
        return False
    print(f"[ASCEND] ASCEND_HOME_PATH={ascend_home}")
    return True


def main() -> int:
    args = parse_args()
    if not ensure_ascend_env():
        return 1

    if args.runs <= 0:
        print("ERROR: --runs must be > 0")
        return 1
    if args.warmup < 0:
        print("ERROR: --warmup must be >= 0")
        return 1

    total_runs = args.warmup + args.runs
    out_root = REPO_ROOT / args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"[stable_compare] left={args.left}")
    print(f"[stable_compare] right={args.right}")
    print(f"[stable_compare] warmup={args.warmup}, measured={args.runs}, total={total_runs}")
    print(f"[stable_compare] output root={out_root}")

    metric_left: Dict[str, List[float]] = {k: [] for k in METRIC_LABELS}
    metric_right: Dict[str, List[float]] = {k: [] for k in METRIC_LABELS}
    metric_delta: Dict[str, List[float]] = {k: [] for k in METRIC_LABELS}
    metric_delta_pct: Dict[str, List[float]] = {k: [] for k in METRIC_LABELS}

    measured = 0
    for i in range(1, total_runs + 1):
        left, right = run_one_pair(args, i, out_root / f"iter_{i:03d}")
        stage = "warmup" if i <= args.warmup else "measured"
        if left.status != "ok" or right.status != "ok":
            print(f"[iter {i:02d}][{stage}] fail: left={left.status}, right={right.status}")
            return 1
        print(f"[iter {i:02d}][{stage}] ok")

        if i <= args.warmup:
            continue

        measured += 1
        lm = Metrics.from_run(left)
        rm = Metrics.from_run(right)
        for key in METRIC_LABELS:
            lv = float(getattr(lm, key))
            rv = float(getattr(rm, key))
            metric_left[key].append(lv)
            metric_right[key].append(rv)
            metric_delta[key].append(rv - lv)
            metric_delta_pct[key].append(pct_delta(lv, rv))

    print("\n=== Aggregate (measured samples) ===")
    print(f"samples={measured}")
    print(
        f"{'metric':30} {'left mean':>12} {'right mean':>12} "
        f"{'delta mean':>12} {'delta%':>9} {'left std':>12} {'right std':>12}"
    )
    print("-" * 93)

    for key, (label, precision, is_int) in METRIC_LABELS.items():
        lm_mean, lm_std = stats(metric_left[key])
        rm_mean, rm_std = stats(metric_right[key])
        d_mean, _ = stats(metric_delta[key])
        p_mean, _ = stats(metric_delta_pct[key])
        print(
            f"{label:30} "
            f"{format_value(lm_mean, precision, is_int)} "
            f"{format_value(rm_mean, precision, is_int)} "
            f"{format_value(d_mean, precision, is_int)} "
            f"{p_mean:>8.1f}% "
            f"{format_value(lm_std, precision, is_int)} "
            f"{format_value(rm_std, precision, is_int)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

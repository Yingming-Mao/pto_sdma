#!/usr/bin/env python3
"""
Compare PTO runtime runs between two workspaces (before/after).

Usage:
  python tools/compare_runs.py \
    --left /path/to/old \
    --right /path/to/new \
    -k examples/host_build_graph/vector_example/kernels \
    -g examples/host_build_graph/vector_example/golden.py \
    -d 0 -p a2a3 --enable-profiling
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic, sleep
from typing import Dict, List, Tuple

REG_SUMMARY = re.compile(
    r"Thread (\d+): completed=(\d+) tasks in ([\d.]+)us \((\d+) loops, ([\d.]+) tasks/loop\)"
)
REG_SCAN = re.compile(r"Thread (\d+):\s+scan:\s+([\d.]+)us \(\s*([\d.]+)%\)")
REG_EARLY = re.compile(r"Thread (\d+):\s+early_ready:\s+([\d.]+)us \(\s*([\d.]+)%\)")
REG_COMPLETE = re.compile(
    r"Thread (\d+):\s+complete:\s+([\d.]+)us \(\s*([\d.]+)%\).*"
)
REG_DISPATCH = re.compile(
    r"Thread (\d+):\s+dispatch:\s+([\d.]+)us \(\s*([\d.]+)%\)\s+\[steal: own=(\d+), steal=(\d+), pct=([\d.]+)%\]"
)
REG_LOCK_TOTAL = re.compile(r"Thread (\d+):\s+total:\s+wait=\s*([\d.]+)us hold=\s*([\d.]+)us")
REG_ORCH_HEADER = re.compile(
    r"=== Orchestrator Profiling: (\d+) tasks, total=([\d.]+)us ==="
)
REG_ORCH_FIELD = re.compile(r"\s{2}([a-z_]+):\s+([\d.]+)us(?:\s+\(([\d.]+)%\))?")
REG_ORCH_AVG_TASK = re.compile(r"\s{2}avg/task\s*:\s+([\d.]+)us")
REG_TM_LOOKUPS = re.compile(r"\s*lookups\s*:.*([0-9]+),\s*inserts:\s*([0-9]+)")
REG_TM_CHAIN = re.compile(r"\s*chain walked\s*:\s+total=([0-9]+),\s+avg=([0-9.]+),\s+max=(\d+)")
REG_TM_OVERLAP = re.compile(r"\s*overlap checks\s*:\s*([0-9]+),\s*hits=([0-9]+)\s+\(([0-9.]+)%\)")

ORCH_FIELD_MAP = {
    "sync_tensormap": "sync_cycle",
    "task_ring_alloc": "alloc_cycle",
    "param_copy": "params_cycle",
    "lookup+dep": "lookup_cycle",
    "heap_alloc": "heap_cycle",
    "tensormap_ins": "insert_cycle",
    "fanin+ready": "fanin_cycle",
    "finalize+SM": "finalize_cycle",
    "scope_end": "scope_end_cycle",
}


def _safe_to_int(v: str) -> int:
    return int(v)


def _safe_to_float(v: str) -> float:
    return float(v)


@dataclass
class ThreadStat:
    completed: int = 0
    total_us: float = 0.0
    scan_us: float = 0.0
    scan_pct: float = 0.0
    early_ready_us: float = 0.0
    early_ready_pct: float = 0.0
    complete_us: float = 0.0
    complete_pct: float = 0.0
    dispatch_us: float = 0.0
    dispatch_pct: float = 0.0
    lock_wait_us: float = 0.0
    lock_hold_us: float = 0.0


@dataclass
class RunResult:
    label: str
    workspace: Path
    return_code: int
    log_file: Path
    device_log: Path | None
    threads: Dict[int, ThreadStat] = field(default_factory=dict)
    orch_tasks: int = 0
    orch_total_us: float = 0.0
    orch_sync_cycle: float = 0.0
    orch_alloc_cycle: float = 0.0
    orch_params_cycle: float = 0.0
    orch_lookup_cycle: float = 0.0
    orch_heap_cycle: float = 0.0
    orch_insert_cycle: float = 0.0
    orch_fanin_cycle: float = 0.0
    orch_finalize_cycle: float = 0.0
    orch_scope_end_cycle: float = 0.0
    orch_avg_task_us: float = 0.0
    tm_lookups: int = 0
    tm_inserts: int = 0
    tm_chain_total: int = 0
    tm_chain_avg: float = 0.0
    tm_chain_max: int = 0
    tm_overlap_checks: int = 0
    tm_overlap_hits: int = 0
    tm_overlap_hit_ratio: float = 0.0
    status: str = ""

    def aggregate(self) -> Dict[str, float]:
        totals = {
            "completed": 0,
            "total_us": 0.0,
            "scan_us": 0.0,
            "scan_pct": 0.0,
            "early_ready_us": 0.0,
            "early_ready_pct": 0.0,
            "complete_us": 0.0,
            "complete_pct": 0.0,
            "dispatch_us": 0.0,
            "dispatch_pct": 0.0,
            "lock_wait_us": 0.0,
            "lock_hold_us": 0.0,
        }

        for s in self.threads.values():
            totals["completed"] += s.completed
            totals["total_us"] += s.total_us
            totals["scan_us"] += s.scan_us
            totals["early_ready_us"] += s.early_ready_us
            totals["complete_us"] += s.complete_us
            totals["dispatch_us"] += s.dispatch_us
            totals["lock_wait_us"] += s.lock_wait_us
            totals["lock_hold_us"] += s.lock_hold_us

        if totals["total_us"] > 0:
            totals["scan_pct"] = 100.0 * totals["scan_us"] / totals["total_us"]
            totals["early_ready_pct"] = 100.0 * totals["early_ready_us"] / totals["total_us"]
            totals["complete_pct"] = 100.0 * totals["complete_us"] / totals["total_us"]
            totals["dispatch_pct"] = 100.0 * totals["dispatch_us"] / totals["total_us"]
        return totals


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run and compare two PTO workspaces.")
    p.add_argument("--left", required=True, help="Left workspace (baseline).")
    p.add_argument("--right", required=True, help="Right workspace (candidate).")
    p.add_argument("-k", "--kernels", required=True, help="Kernels directory.")
    p.add_argument("-g", "--golden", required=True, help="Golden script.")
    p.add_argument("-d", "--device", type=int, default=0, help="Device id.")
    p.add_argument("-p", "--platform", default="a2a3", choices=["a2a3", "a2a3sim"], help="Platform.")
    p.add_argument("--case", default=None, help="Run specific case.")
    p.add_argument("--all", action="store_true", help="Run all cases.")
    p.add_argument("--enable-profiling", action="store_true", help="Enable profiling.")
    p.add_argument("--log-level", default="info", choices=["error", "warn", "info", "debug"], help="run_example log level.")
    p.add_argument("--extra", default="", help="Extra args passed to run_example, shell style string.")
    p.add_argument("--left-label", default="left", help="Label for left workspace.")
    p.add_argument("--right-label", default="right", help="Label for right workspace.")
    p.add_argument("--timeout", type=int, default=0, help="Per-run timeout seconds, 0 means no timeout.")
    p.add_argument("--wait-log", type=int, default=25, help="Seconds to wait for new device log.")
    p.add_argument("--out-dir", default="outputs/compare_runs", help="Script output directory.")
    return p.parse_args()


def get_repo_root(path: str) -> Path:
    return Path(path).resolve()


def get_device_log_dir(device_id: int) -> Path | None:
    ascend_work_path = os.environ.get("ASCEND_WORK_PATH")
    if ascend_work_path:
        d = Path(ascend_work_path).expanduser() / "log" / "debug" / f"device-{device_id}"
        if d.exists():
            return d
    home_default = Path.home() / "ascend" / "log" / "debug" / f"device-{device_id}"
    if home_default.exists():
        return home_default
    return None


def snapshot_logs(log_dir: Path | None) -> Tuple[Path, set]:
    if not log_dir or not log_dir.exists():
        return log_dir, set() if log_dir else set()
    return log_dir, set(log_dir.glob("*.log"))


def latest_log(log_dir: Path, before: set, timeout: int) -> Path | None:
    if not log_dir:
        return None
    deadline = monotonic() + timeout
    while timeout > 0 and monotonic() < deadline:
        current = set(log_dir.glob("*.log"))
        added = current - before
        if added:
            return max(added, key=lambda p: p.stat().st_mtime)
        sleep(0.5)
    # fallback: pick latest file in dir
    current = list(log_dir.glob("*.log"))
    if not current:
        return None
    return max(current, key=lambda p: p.stat().st_mtime)


def run_one(name: str, ws: Path, kernels: Path, golden: Path, args: argparse.Namespace,
            out_root: Path) -> RunResult:
    cmd = [sys.executable, str(ws / "examples/scripts/run_example.py"), "-k", str(kernels), "-g", str(golden), "-d", str(args.device), "-p", args.platform, "--log-level", args.log_level]
    if args.case:
        cmd += ["--case", args.case]
    if args.all:
        cmd.append("--all")
    if args.enable_profiling:
        cmd.append("--enable-profiling")
    if args.extra:
        cmd += shlex.split(args.extra)

    device_dir, before_logs = snapshot_logs(get_device_log_dir(args.device))

    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    run_log = out_dir / "run.log"

    env = os.environ.copy()
    env["PTO_LOG_LEVEL"] = args.log_level

    print(f"\n=== Run {name} ({ws}) ===")
    print("CMD:", " ".join(shlex.quote(x) for x in cmd))

    with run_log.open("w", encoding="utf-8", errors="ignore") as fp:
        proc = subprocess.run(cmd, cwd=ws, stdout=fp, stderr=subprocess.STDOUT, env=env, timeout=args.timeout if args.timeout > 0 else None)

    device_log = latest_log(device_dir, before_logs, args.wait_log) if device_dir else None
    return RunResult(
        label=name,
        workspace=ws,
        return_code=proc.returncode,
        log_file=run_log,
        device_log=device_log,
        status="ok" if proc.returncode == 0 else f"fail({proc.returncode})",
    )


def parse_device_log(path: Path, run: RunResult | None = None) -> Dict[int, ThreadStat]:
    threads: Dict[int, ThreadStat] = {}
    in_tensor_map_section = False
    if not path or not path.exists():
        return threads

    with path.open("r", encoding="utf-8", errors="ignore") as fp:
        for line in fp:
            m = REG_SUMMARY.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.completed = int(m.group(2))
                s.total_us = float(m.group(3))
                continue
            m = REG_SCAN.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.scan_us = float(m.group(2))
                s.scan_pct = float(m.group(3))
                continue
            m = REG_EARLY.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.early_ready_us = float(m.group(2))
                s.early_ready_pct = float(m.group(3))
                continue
            m = REG_COMPLETE.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.complete_us = float(m.group(2))
                s.complete_pct = float(m.group(3))
                continue
            m = REG_DISPATCH.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.dispatch_us = float(m.group(2))
                s.dispatch_pct = float(m.group(3))
                continue
            m = REG_LOCK_TOTAL.search(line)
            if m:
                tid = int(m.group(1))
                s = threads.setdefault(tid, ThreadStat())
                s.lock_wait_us = float(m.group(2))
                s.lock_hold_us = float(m.group(3))
                continue

            m = REG_ORCH_HEADER.search(line)
            if m and run is not None:
                run.orch_tasks = int(m.group(1))
                run.orch_total_us = float(m.group(2))
                in_tensor_map_section = False
                continue

            m = REG_ORCH_FIELD.search(line)
            if m and run is not None:
                field = m.group(1)
                value = float(m.group(2))
                attr = ORCH_FIELD_MAP.get(field)
                if attr is not None:
                    setattr(run, f"orch_{attr}", value)
                if field == "scope_end":
                    run.orch_scope_end_cycle = value
                continue

            m = REG_ORCH_AVG_TASK.search(line)
            if m and run is not None:
                run.orch_avg_task_us = float(m.group(1))
                continue

            if "TensorMap Lookup Stats" in line:
                in_tensor_map_section = True
                continue

            if in_tensor_map_section and run is not None:
                m = REG_TM_LOOKUPS.search(line)
                if m:
                    run.tm_lookups = int(m.group(1))
                    run.tm_inserts = int(m.group(2))
                    continue
                m = REG_TM_CHAIN.search(line)
                if m:
                    run.tm_chain_total = int(m.group(1))
                    run.tm_chain_avg = float(m.group(2))
                    run.tm_chain_max = int(m.group(3))
                    continue
                m = REG_TM_OVERLAP.search(line)
                if m:
                    run.tm_overlap_checks = int(m.group(1))
                    run.tm_overlap_hits = int(m.group(2))
                    run.tm_overlap_hit_ratio = float(m.group(3))
                    continue

            if in_tensor_map_section and line.strip() == "":
                in_tensor_map_section = False

    return threads


def render_run(run: RunResult) -> None:
    if run.device_log and run.device_log.exists():
        run.threads = parse_device_log(run.device_log, run)
    totals = run.aggregate()
    print(f"\n[{run.label}]")
    print(f"  workspace: {run.workspace}")
    print(f"  status: {run.status}")
    print(f"  run log: {run.log_file}")
    print(f"  device log: {run.device_log if run.device_log else 'N/A'}")
    print("  scheduler summary:")
    print(f"    completed:      {int(totals['completed'])}")
    print(f"    total:          {totals['total_us']:.3f}us")
    print(f"    scan:           {totals['scan_us']:.3f}us ({totals['scan_pct']:.2f}%)")
    print(f"    early_ready:    {totals['early_ready_us']:.3f}us ({totals['early_ready_pct']:.2f}%)")
    print(f"    complete:       {totals['complete_us']:.3f}us ({totals['complete_pct']:.2f}%)")
    print(f"    dispatch:       {totals['dispatch_us']:.3f}us ({totals['dispatch_pct']:.2f}%)")
    print(f"    lock wait/hold: {totals['lock_wait_us']:.3f}us / {totals['lock_hold_us']:.3f}us")
    if run.orch_tasks > 0:
        print("  orchestrator summary:")
        print(f"    tasks:          {run.orch_tasks}")
        print(f"    total:          {run.orch_total_us:.3f}us")
        print(f"    lookup+dep:     {run.orch_lookup_cycle:.3f}us")
        print(f"    tensormap_ins:  {run.orch_insert_cycle:.3f}us")
        print(f"    avg/task:       {run.orch_avg_task_us:.3f}us")
    if run.tm_lookups > 0 or run.tm_inserts > 0:
        print("  tensor map summary:")
        print(f"    lookups:        {run.tm_lookups}")
        print(f"    inserts:        {run.tm_inserts}")
        print(f"    overlap checks: {run.tm_overlap_checks}")
        print(f"    overlap hits:   {run.tm_overlap_hits} ({run.tm_overlap_hit_ratio:.1f}%)")
        print(f"    chain max:      {run.tm_chain_max}")


def pct_delta(a: float, b: float) -> float:
    if a == 0:
        return 0.0 if b == 0 else float("inf")
    return (b - a) / a * 100.0


def print_compare(left: RunResult, right: RunResult) -> None:
    la = left.aggregate()
    ra = right.aggregate()

    print("\n=== Compare ===")
    keys = [
        ("completed", "tasks", 0),
        ("total_us", "scheduler total(us)", 3),
        ("early_ready_us", "early_ready us", 3),
        ("early_ready_pct", "early_ready%", 2),
        ("scan_us", "scan us", 3),
        ("scan_pct", "scan%", 2),
        ("complete_us", "complete us", 3),
        ("dispatch_us", "dispatch us", 3),
        ("lock_wait_us", "lock wait us", 3),
        ("lock_hold_us", "lock hold us", 3),
    ]
    orch_keys = [
        ("orch_total_us", "orch total(us)", 3),
        ("orch_lookup_cycle", "lookup+dep us", 3),
        ("orch_insert_cycle", "tensormap_ins us", 3),
        ("orch_avg_task_us", "orch avg/task us", 3),
    ]
    if left.orch_total_us > 0 or right.orch_total_us > 0:
        print(f"\n{'[orchestrator]':<20} {'left':>14} {'right':>14} {'delta(%)':>10}")
        print("-" * 66)
        for k, name, fmt in orch_keys:
            lv = getattr(left, k)
            rv = getattr(right, k)
            if fmt == 0:
                ltxt = f"{int(lv)}"
                rtxt = f"{int(rv)}"
            else:
                ltxt = f"{lv:.{fmt}f}"
                rtxt = f"{rv:.{fmt}f}"
            d = pct_delta(lv, rv)
            dtxt = f"{d:.1f}%" if d != float("inf") else "inf"
            print(f"{name:20} {ltxt:>14} {rtxt:>14} {dtxt:>10}")

    if (left.tm_overlap_checks > 0 or right.tm_overlap_checks > 0 or
            left.tm_lookups > 0 or right.tm_lookups > 0):
        print(f"\n{'[tensor_map]':<20} {'left':>14} {'right':>14} {'delta(%)':>10}")
        print("-" * 66)
        lrat = left.tm_overlap_hit_ratio
        rrat = right.tm_overlap_hit_ratio
        print(f"{'overlap checks':20} {left.tm_overlap_checks:>14d} {right.tm_overlap_checks:>14d} {pct_delta(left.tm_overlap_checks, right.tm_overlap_checks):>10.1f}%")
        print(f"{'overlap hits':20} {left.tm_overlap_hits:>14d} {right.tm_overlap_hits:>14d} {pct_delta(left.tm_overlap_hits, right.tm_overlap_hits):>10.1f}%")
        print(f"{'overlap hit%':20} {lrat:>14.2f} {rrat:>14.2f} {pct_delta(lrat, rrat):>10.1f}%")

    left_label = left.label
    right_label = right.label
    print(f"{'metric':20} {left_label:>14} {right_label:>14} {'delta(%)':>10}")
    print("-" * 66)
    for k, name, fmt in keys:
        lv = la[k]
        rv = ra[k]
        if fmt == 0:
            ltxt = f"{int(lv)}"
            rtxt = f"{int(rv)}"
        else:
            ltxt = f"{lv:.{fmt}f}"
            rtxt = f"{rv:.{fmt}f}"
        delta = pct_delta(lv, rv)
        d = f"{delta:.1f}%" if delta != float("inf") else "inf"
        print(f"{name:20} {ltxt:>14} {rtxt:>14} {d:>10}")


def main() -> int:
    args = parse_args()
    left_ws = get_repo_root(args.left)
    right_ws = get_repo_root(args.right)
    kernels = Path(args.kernels)
    golden = Path(args.golden)

    out_root = Path(args.out_dir) / args.platform
    out_root.mkdir(parents=True, exist_ok=True)

    left = run_one(args.left_label, left_ws, kernels, golden, args, out_root / "left")
    right = run_one(args.right_label, right_ws, kernels, golden, args, out_root / "right")

    render_run(left)
    render_run(right)
    print_compare(left, right)

    return 0 if (left.return_code == 0 and right.return_code == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

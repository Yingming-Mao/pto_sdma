#!/usr/bin/env python3
"""
Run dispatch_stress example repeatedly and export timing statistics.

Examples:
  # baseline run on current workspace
  python3 examples/scripts/bench_dispatch_stress.py \
    --kernels examples/tensormap_and_ringbuffer/dispatch_stress/kernels \
    --golden examples/tensormap_and_ringbuffer/dispatch_stress/golden.py \
    --platform a2a3 \
    --cases Medium \
    --runs 10 \
    --out /tmp/dispatch_stress_baseline.json

  # compare two runs
  python3 examples/scripts/bench_dispatch_stress.py \
    --compare /tmp/dispatch_stress_baseline.json /tmp/dispatch_stress_opt.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from statistics import median
from typing import Any, Dict, List


INIT_TO_LAUNCH_RE = re.compile(r"Total init-to-launch: ([0-9.]+)s")
PASS_MARK_RE = re.compile(r"\bTEST PASSED\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bench dispatch_stress example")
    sub = parser.add_subparsers(dest="mode", required=True)

    run_parser = sub.add_parser("run", help="Run benchmark and export JSON")
    run_parser.add_argument("--kernels", required=True)
    run_parser.add_argument("--golden", required=True)
    run_parser.add_argument("--platform", default="a2a3")
    run_parser.add_argument("--device", type=int, default=0)
    run_parser.add_argument(
        "--cases",
        nargs="+",
        default=["Small", "Medium", "Large"],
        help="Case names passed to run_example --case",
    )
    run_parser.add_argument("--runs", type=int, default=10)
    run_parser.add_argument("--warmup", type=int, default=1)
    run_parser.add_argument("--python", default="python3")
    run_parser.add_argument("--run-example", dest="run_example", default="examples/scripts/run_example.py")
    run_parser.add_argument("--ascend-toolkit-setenv", default="/usr/local/Ascend/ascend-toolkit/latest/bin/setenv.bash")
    run_parser.add_argument("--ascend-driver-setenv", default="/usr/local/Ascend/driver/bin/setenv.bash")
    run_parser.add_argument("--source-ascend", action="store_true", default=True)
    run_parser.add_argument("--no-source-ascend", dest="source_ascend", action="store_false")
    run_parser.add_argument("--label", default="run")
    run_parser.add_argument("--workdir", default=".")
    run_parser.add_argument("--out", required=True, help="Output JSON path")

    cmp_parser = sub.add_parser("compare", help="Compare two exported JSON files")
    cmp_parser.add_argument("before_json")
    cmp_parser.add_argument("after_json")

    return parser.parse_args()


def build_shell_cmd(
    *,
    python_bin: str,
    run_example: str,
    workdir: str,
    kernels: str,
    golden: str,
    platform: str,
    device: int,
    case: str,
    source_ascend: bool,
    toolkit_setenv: str,
    driver_setenv: str,
) -> List[str]:
    cmd = [
        python_bin,
        run_example,
        "-k",
        kernels,
        "-g",
        golden,
        "-p",
        platform,
        "-d",
        str(device),
        "--case",
        case,
    ]
    cmd_escaped = " ".join(shlex.quote(p) for p in cmd)

    if source_ascend:
        return [
            "bash",
            "-lc",
            (
                f'cd "{workdir}" && '
                f'source "{toolkit_setenv}" >/dev/null 2>&1 || true; '
                f'source "{driver_setenv}" >/dev/null 2>&1 || true; '
                f"{cmd_escaped}"
            ),
        ]

    return ["bash", "-lc", f'cd "{workdir}" && {cmd_escaped}']


def run_once(
    cmd: List[str],
) -> Dict[str, Any]:
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    output = proc.stdout + "\n" + proc.stderr

    match = INIT_TO_LAUNCH_RE.search(output)
    init_to_launch_ms = float(match.group(1)) * 1000.0 if match else math.nan
    passed = PASS_MARK_RE.search(output) is not None and proc.returncode == 0
    tail = output.strip().splitlines()[-8:]

    return {
        "passed": passed,
        "wall_ms": elapsed_ms,
        "init_to_launch_ms": init_to_launch_ms,
        "return_code": proc.returncode,
        "tail": tail,
    }


def stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "avg": math.nan, "min": math.nan, "max": math.nan, "median": math.nan}
    return {
        "count": len(values),
        "avg": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
        "median": median(values),
    }


def format_stats(prefix: str, data: Dict[str, float]) -> str:
    if data["count"] == 0:
        return f"{prefix}: no valid samples"
    return (
        f"{prefix}: count={int(data['count'])} "
        f"avg={data['avg']:.3f}ms min={data['min']:.3f}ms "
        f"max={data['max']:.3f}ms median={data['median']:.3f}ms"
    )


def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    workdir = str(Path(args.workdir).resolve())
    if not Path(args.out).parent.exists():
        raise RuntimeError(f"Output directory not exists: {Path(args.out).parent}")

    result: Dict[str, Any] = {
        "meta": {
            "kernel_path": args.kernels,
            "golden": args.golden,
            "platform": args.platform,
            "device": args.device,
            "runs": args.runs,
            "warmup": args.warmup,
            "label": args.label,
            "workdir": workdir,
        },
        "cases": {},
    }

    for case_name in args.cases:
        print(f"\n===== {case_name} x {args.runs} (warmup={args.warmup}) =====")
        shell_cmd = build_shell_cmd(
            python_bin=args.python,
            run_example=args.run_example,
            workdir=workdir,
            kernels=args.kernels,
            golden=args.golden,
            platform=args.platform,
            device=args.device,
            case=case_name,
            source_ascend=args.source_ascend,
            toolkit_setenv=args.ascend_toolkit_setenv,
            driver_setenv=args.ascend_driver_setenv,
        )

        wall_samples: List[float] = []
        init_samples: List[float] = []
        pass_count = 0
        fail_records = []

        total_runs = args.warmup + args.runs
        for i in range(1, total_runs + 1):
            rec = run_once(shell_cmd)
            if i <= args.warmup:
                print(f"[{case_name} warmup #{i}] skip", "PASS" if rec["passed"] else "FAIL")
                continue

            wall_samples.append(rec["wall_ms"])
            if not math.isnan(rec["init_to_launch_ms"]):
                init_samples.append(rec["init_to_launch_ms"])
            if rec["passed"]:
                pass_count += 1
            else:
                fail_records.append({
                    "run": i - args.warmup,
                    "wall_ms": rec["wall_ms"],
                    "init_to_launch_ms": rec["init_to_launch_ms"],
                    "return_code": rec["return_code"],
                    "tail": rec["tail"],
                })

            print(
                f"[{case_name} #{i - args.warmup}] "
                f"{'PASS' if rec['passed'] else 'FAIL'} "
                f"wall={rec['wall_ms']:.1f}ms "
                f"init_to_launch={rec['init_to_launch_ms']:.1f}ms"
            )

        wall_stats = stats(wall_samples)
        init_stats = stats(init_samples)
        case_result = {
            "passed": pass_count,
            "total": len(wall_samples),
            "failures": fail_records,
            "wall_ms": wall_samples,
            "init_to_launch_ms": init_samples,
            "wall_stats": wall_stats,
            "init_to_launch_stats": init_stats,
        }
        result["cases"][case_name] = case_result

        print(f"[{case_name}] pass={pass_count}/{len(wall_samples)}")
        print(format_stats("[wall_ms]", wall_stats))
        print(format_stats("[init_to_launch_ms]", init_stats))

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=2)
    print(f"\nResult exported to: {args.out}")
    return result


def compare_results(before_path: str, after_path: str) -> None:
    before = json.loads(Path(before_path).read_text(encoding="utf-8"))
    after = json.loads(Path(after_path).read_text(encoding="utf-8"))

    print("===== Compare Report =====")
    print(f"Before: {before_path}")
    print(f"After:  {after_path}")

    for case_name, before_case in before.get("cases", {}).items():
        after_case = after.get("cases", {}).get(case_name)
        if after_case is None:
            print(f"\nCase {case_name}: missing in after")
            continue

        print(f"\nCase {case_name}")
        bs = before_case.get("wall_stats", {})
        as_ = after_case.get("wall_stats", {})
        print(
            f" wall_ms median: before={bs.get('median', math.nan):.3f}ms "
            f"after={as_.get('median', math.nan):.3f}ms"
        )
        print(
            f" wall_ms avg:    before={bs.get('avg', math.nan):.3f}ms "
            f"after={as_.get('avg', math.nan):.3f}ms"
        )

        init_bs = before_case.get("init_to_launch_stats", {})
        init_as = after_case.get("init_to_launch_stats", {})
        print(
            f" init_to_launch median: before={init_bs.get('median', math.nan):.3f}ms "
            f"after={init_as.get('median', math.nan):.3f}ms"
        )
        print(
            f" init_to_launch avg:    before={init_bs.get('avg', math.nan):.3f}ms "
            f"after={init_as.get('avg', math.nan):.3f}ms"
        )

        before_wall = bs.get("median")
        after_wall = as_.get("median")
        before_init = init_bs.get("median")
        after_init = init_as.get("median")
        if before_wall and not math.isnan(before_wall) and after_wall is not None and not math.isnan(after_wall):
            if before_wall != 0:
                print(f" wall_ms delta median: {(after_wall - before_wall) / before_wall * 100:.2f}%")
        if before_init and not math.isnan(before_init) and after_init is not None and not math.isnan(after_init):
            if before_init != 0:
                print(f" init_to_launch delta median: {(after_init - before_init) / before_init * 100:.2f}%")


def main() -> int:
    args = parse_args()
    if args.mode == "run":
        run_benchmark(args)
        return 0

    if args.mode == "compare":
        compare_results(args.before_json, args.after_json)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""The report's accuracy tables: Avg@16 (%) at step 100, the mean over the pair's benchmarks, the difference from OPRD
with its 95% CI (paired bootstrap over problems) and the share of the student-teacher gap closed.

    python analysis/results_table.py --out-dir $OUT_DIR                    # DeepSeek pair, all settings
    python analysis/results_table.py --out-dir $OUT_DIR --pair qwen3_4b    # OPRD and dynamic equal shares

Runs that are not there yet are left out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from configs import BENCHMARK_LABELS, PAIRS, SETTINGS, run_name
from eval_scores import accuracy, average, baseline_scores, paired_bootstrap, scores


def signed(x: float) -> str:
    return "0.0" if round(x, 1) == 0 else f"{x:+.1f}"


def table(out_dir: Path, pair_key: str, step: int) -> str:
    pair = PAIRS[pair_key]
    student, teacher = (baseline_scores(out_dir, pair.baseline, who) for who in ("student", "teacher"))

    def mean(values) -> float:
        return float(np.mean(accuracy(values, pair.benchmarks)))

    def row(label: str, values, difference: str = "", gap: bool = False) -> str:
        closed = ""
        if gap and student and teacher:
            closed = f"{100 * (mean(values) - mean(student)) / (mean(teacher) - mean(student)):.0f}%"
        per_benchmark = [f"{x:.1f}" for x in accuracy(values, pair.benchmarks)]
        return "| " + " | ".join([label, *per_benchmark, f"{mean(values):.1f}", difference, closed]) + " |"

    columns = ["Setting", *(BENCHMARK_LABELS[b] for b in pair.benchmarks), "Mean", "Δ vs. OPRD [95% CI]", "Gap closed"]
    lines = [f"{pair.label} pair, Avg@16 (%) at step {step}", "", "| " + " | ".join(columns) + " |",
             "|" + "---|" * len(columns)]
    lines += [row(label, values) for label, values in (("Student (step 0)", student), ("Teacher", teacher)) if values]
    uniform = scores(out_dir, run_name(pair, "uniform"), step)
    for group, label, methods in SETTINGS:
        runs = [s for m in methods if (s := scores(out_dir, run_name(pair, m), step)) is not None]
        if not runs:
            continue
        values = average(runs)
        difference = ""
        if uniform is not None and methods != ("uniform",):
            point, low, high = (signed(x) for x in paired_bootstrap(values, uniform, pair.benchmarks))
            difference = f"{point} [{low}, {high}]"
        label = f"{group}: {label}" if group else label
        if len(runs) > 1:
            label += f" (mean of {len(runs)} runs)"
        lines.append(row(label, values, difference, gap=True))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--pair", choices=PAIRS, default="deepseek")
    parser.add_argument("--step", type=int, default=100)
    args = parser.parse_args()
    if not args.out_dir.is_dir():
        raise SystemExit(f"{args.out_dir} is not a directory")
    print(table(args.out_dir, args.pair, args.step))


if __name__ == "__main__":
    main()

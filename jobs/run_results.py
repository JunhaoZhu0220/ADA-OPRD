"""One run's Avg@16 next to the student, the teacher and OPRD's Table 2 (wandb run <name>, <out>/<name>/results.md).

    python jobs/run_results.py baselines --out-dir <dir> --name <name>   # after the val_only runs
    python jobs/run_results.py final --out-dir <dir> --name <name>       # after training

final logs to wandb once, after training and all checkpoint evaluations (each wandb session sends an e-mail).
Run only while no other process writes to that wandb run.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

BENCHMARKS = {"AIME24": "AIME24", "AIME25": "AIME25", "AMC23": "AIMO"}
PAPER = {
    "Teacher (JustRL-1.5B)": (50.8, 35.6, 79.5),
    "Student (R1-distill-1.5B)": (32.9, 21.9, 62.2),
    "OPRD-Vanilla": (49.8, 34.6, 79.1),
}
STEP_LINE = re.compile(r" - Step (\d+): (.*)$")
METRIC = re.compile(r"'val-core/([^/']+)/acc/mean@16': (?:np\.float64\()?([0-9.eE+-]+)")


def read_validation(log_file: Path) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    if not log_file.exists():
        return out
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        m = STEP_LINE.search(line)
        if not m:
            continue
        values = {BENCHMARKS[k]: 100 * float(v) for k, v in METRIC.findall(m.group(2)) if k in BENCHMARKS}
        if len(values) == len(BENCHMARKS):
            out[int(m.group(1))] = {col: values[col] for col in BENCHMARKS.values()}
    return out


def read_checkpoint_evals(out_dir: Path, name: str) -> dict[int, dict[str, float]]:
    out: dict[int, dict[str, float]] = {}
    for d in out_dir.glob(f"{name}-val_step*"):
        m = re.fullmatch(rf"{re.escape(name)}-val_step(\d+)", d.name)
        vals = read_validation(d / "logs" / "terminal" / f"{d.name}.log") if m else {}
        if vals:
            out[int(m.group(1))] = vals[max(vals)]
    return out


def pending_checkpoint_evals(out_dir: Path, name: str) -> list[int]:
    pending = []
    for marker in (out_dir / name).glob(".eval_submitted_*"):
        step = marker.name.rsplit("_", 1)[1]
        if step.isdigit() and not (out_dir / f"{name}-val_step{step}" / ".done").exists():
            pending.append(int(step))
    return sorted(pending)


def row(label: str, values: dict[str, float] | tuple[float, ...]) -> list:
    nums = list(values.values()) if isinstance(values, dict) else list(values)
    return [label, *[round(x, 1) for x in nums], round(sum(nums) / len(nums), 1)]


def collect(
    out_dir: Path, name: str, mode: str, labels: dict[str, str], paper: bool, baseline_name: str,
    method_label: str,
) -> tuple[list[list], dict[str, float]]:
    log = lambda n: out_dir / n / "logs" / "terminal" / f"{n}.log"  # noqa: E402
    rows, summary = [], {}
    for who in ("teacher", "student"):
        if paper:
            rows.append(row(f"{labels[who]}, paper", PAPER[labels[who]]))
        vals = read_validation(log(f"{baseline_name}-val_{who}"))
        if vals:
            ours = vals[max(vals)]
            rows.append(row(f"{labels[who]}, ours", ours))
            summary.update({f"baseline/{who}/{k}": v for k, v in ours.items()})
    if mode == "final":
        if paper:
            rows.append(row("OPRD-Vanilla, paper", PAPER["OPRD-Vanilla"]))
        vals = {**read_checkpoint_evals(out_dir, name), **read_validation(log(name))}
        if vals:
            last = max(vals)
            best = max(vals, key=lambda s: sum(vals[s].values()))
            rows.append(row(f"{method_label}, ours, step {last}", vals[last]))
            rows.append(row(f"{method_label}, ours, best (step {best})", vals[best]))
            summary.update({f"final/step{last}/{k}": v for k, v in vals[last].items()})
            summary.update({f"final/best/{k}": v for k, v in vals[best].items()})
            summary["final/best_step"] = best
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["baselines", "final"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--baseline-name", help="run whose val_only baselines to read (default: --name)")
    parser.add_argument("--teacher-label", default="Teacher (JustRL-1.5B)")
    parser.add_argument("--student-label", default="Student (R1-distill-1.5B)")
    parser.add_argument("--method-label", help="label of this run's trained student (default: --name)")
    parser.add_argument("--no-paper", action="store_true", help="other model pairs: no Table 2 rows")
    parser.add_argument("--benchmarks", help="data_source=column,... in table order "
                        "(default AIME24=AIME24,AIME25=AIME25,AMC23=AIMO); needs --no-paper")
    parser.add_argument("--if-ready", action="store_true",
                        help="final, from a checkpoint evaluation job: do nothing unless training has finished")
    parser.add_argument("--force", action="store_true",
                        help="final: log to wandb even if evaluations are pending or it was logged already")
    args = parser.parse_args()
    if args.benchmarks:
        if not args.no_paper:
            parser.error("--benchmarks needs --no-paper: the paper rows have the default three columns")
        BENCHMARKS.clear()
        BENCHMARKS.update(pair.split("=", 1) for pair in args.benchmarks.split(","))

    run_dir = args.out_dir / args.name
    if args.mode == "final":
        if args.if_ready and not (run_dir / ".training_finished").exists():
            print(f"{args.name}: training not finished, results/final left to its end")
            return
        if not args.if_ready:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / ".training_finished").touch()

    columns = ["model", *BENCHMARKS.values(), "Avg"]
    labels = {"teacher": args.teacher_label, "student": args.student_label}
    rows, summary = collect(args.out_dir, args.name, args.mode, labels, paper=not args.no_paper,
                            baseline_name=args.baseline_name or args.name, method_label=args.method_label or args.name)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    table_md = "\n".join(lines)
    print(table_md)
    (args.out_dir / args.name).mkdir(parents=True, exist_ok=True)
    (args.out_dir / args.name / "results.md").write_text(f"Avg@16 (%), {args.mode}\n\n{table_md}\n")
    if args.no_wandb:
        return
    lock = None
    if args.mode == "final" and not args.force:
        pending = pending_checkpoint_evals(args.out_dir, args.name)
        if pending:
            print(f"{args.name}: wandb results/final waits for the checkpoint evaluations of steps {pending}")
            return
        lock = run_dir / ".final_logged"
        try:
            lock.mkdir()
        except FileExistsError:
            print(f"{args.name}: results/final already logged to wandb ({lock}; --force to log again)")
            return

    import wandb

    try:
        run = wandb.init(
            entity=os.environ.get("WANDB_ENTITY"),
            project=os.environ.get("WANDB_PROJECT"),
            id=args.name,
            name=args.name,
            resume="allow",
        )
        run.log({f"results/{args.mode}": wandb.Table(columns=columns, data=rows)})
        run.summary.update(summary)
        run.finish()
    except BaseException:
        if lock is not None:
            lock.rmdir()
        raise


if __name__ == "__main__":
    main()

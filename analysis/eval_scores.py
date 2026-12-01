from __future__ import annotations

import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ("AIME24", "AIME25", "AIMO", "MATH-500")
RESPONSES = 16
Problem = tuple[str, str]


@lru_cache
def _problems() -> tuple[tuple[str, str], ...]:
    data = Path(os.environ.get("UPSTREAM", ROOT / "oprd")) / "datasets" / "test_data"
    rows = [(str(prompt[0]["content"]), bench) for bench in BENCHMARKS
            for prompt in pd.read_parquet(data / bench / "test.parquet")["prompt"]]
    return tuple(sorted(rows, key=lambda row: -len(row[0])))


@lru_cache(maxsize=None)
def benchmark_of(prompt: str) -> str:
    for text, bench in _problems():
        if text in prompt:
            return bench
    raise ValueError(f"not a test problem: {prompt[:120]!r}")


def read_scores(path: Path) -> dict[Problem, float]:
    answers: dict[Problem, list[bool]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            answers[(benchmark_of(row["input"]), row["input"])].append(str(row["acc"]) == "True")
    short = [p for p, a in answers.items() if len(a) % RESPONSES]
    if short:
        raise ValueError(f"{path}: {len(short)} problems without a multiple of {RESPONSES} responses")
    return {problem: float(np.mean(a)) for problem, a in answers.items()}


def scores(out_dir: Path, run: str, step: int) -> dict[Problem, float] | None:
    name = f"{run}-val_step{step}"
    for path in (out_dir / name / "logs" / "validation_log" / name / "0.jsonl",
                 out_dir / run / "logs" / "validation_log" / run / f"{step}.jsonl"):
        if path.exists():
            return read_scores(path)
    return None


def baseline_scores(out_dir: Path, baseline: str, who: str) -> dict[Problem, float] | None:
    name = f"{baseline}-val_{who}"
    path = out_dir / name / "logs" / "validation_log" / name / "0.jsonl"
    return read_scores(path) if path.exists() else None


def average(runs: list[dict[Problem, float]]) -> dict[Problem, float]:
    return {problem: float(np.mean([r[problem] for r in runs])) for problem in runs[0]}


def accuracy(values: dict[Problem, float], benchmarks: tuple[str, ...]) -> list[float]:
    return [100 * float(np.mean([v for (b, _), v in values.items() if b == bench])) for bench in benchmarks]


def paired_bootstrap(a: dict[Problem, float], b: dict[Problem, float], benchmarks: tuple[str, ...],
                     resamples: int = 10_000) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    point, draws = 0.0, np.zeros(resamples)
    for bench in benchmarks:
        problems = sorted(p for p in a if p[0] == bench)
        if problems != sorted(p for p in b if p[0] == bench):
            raise ValueError(f"{bench}: the two runs were evaluated on different problems")
        diff = np.array([a[p] - b[p] for p in problems])
        point += diff.mean() / len(benchmarks)
        draws += diff[rng.integers(0, len(diff), size=(resamples, len(diff)))].mean(axis=1) / len(benchmarks)
    low, high = np.percentile(draws, [2.5, 97.5])
    return 100 * float(point), 100 * float(low), 100 * float(high)

from __future__ import annotations

import re
from pathlib import Path

STEP_LINE = re.compile(r" - Step (\d+): (.*)$")
METRIC = re.compile(r"'([^']+)': (?:np\.float64\(|tensor\()?([0-9.eE+-]+)")


def step_metrics(out_dir: Path, run: str) -> dict[int, dict[str, float]]:
    path = out_dir / run / "logs" / "terminal" / f"{run}.log"
    out: dict[int, dict[str, float]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if match := STEP_LINE.search(line):
            metrics = {name: float(value) for name, value in METRIC.findall(match.group(2))}
            out[int(match.group(1))] = {**out.get(int(match.group(1)), {}), **metrics}
    return out


def layers(metrics: dict[str, float], name: str) -> list[float]:
    prefix = f"rep_layer/{name}/"
    return [metrics[k] for k in sorted(k for k in metrics if k.startswith(prefix))]

"""Each layer's share of the loss, w_l d_l / sum_k w_k d_k, over a run's first and last steps (the report's Figure 2).

    python analysis/layer_shares.py --out-dir $OUT_DIR --run <run> [<run> ...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from run_logs import layers, step_metrics

SECTIONS = ((1, 10), (11, 19), (20, 28))


def shares(metrics: dict[int, dict[str, float]], steps: list[int]) -> np.ndarray:
    terms = [np.array(layers(metrics[s], "w")) * np.array(layers(metrics[s], "d")) for s in steps]
    return 100 * np.mean([t / t.sum() for t in terms], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--start", type=int, default=4, help="steps averaged at the start")
    parser.add_argument("--end", type=int, default=10, help="steps averaged at the end")
    args = parser.parse_args()
    for run in args.run:
        metrics = {s: m for s, m in step_metrics(args.out_dir, run).items() if layers(m, "d")}
        steps = sorted(metrics)
        for name, window in (("start", steps[:args.start]), ("end", steps[-args.end:])):
            values = shares(metrics, window)
            print(f"{run}, {name} (steps {window[0]}-{window[-1]}):", " ".join(f"{v:.2f}" for v in values))
            if len(values) == SECTIONS[-1][1]:
                print("  " + ", ".join(f"layers {a}-{b}: {values[a - 1:b].sum():.1f}%" for a, b in SECTIONS))


if __name__ == "__main__":
    main()

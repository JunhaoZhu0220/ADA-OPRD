"""Static layer weights from a uniform OPRD run: w_l = p_l mean(dbar) / dbar_l, with dbar_l the mean of d_l over the
first steps. p_l = 1/L, or with --section a-b a 60% share for layers a..b and 40% for the others, split evenly.

    python analysis/static_weights.py --out-dir $OUT_DIR --run ada-r1distill1.5b-vanilla-uniform-s100 [--section 11-19]

Prints the value of REP_LAYER_WEIGHTS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from run_logs import layers, step_metrics

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layer_weighting"))
from ada_weight_rules import equal_weights, section_shares  # noqa: E402


def static_weights(out_dir: Path, run: str, steps: int, section: str, share: float) -> list[float]:
    metrics = step_metrics(out_dir, run)
    missing = [s for s in range(1, steps + 1) if not layers(metrics.get(s, {}), "d")]
    if missing:
        raise SystemExit(f"{run}: no per-layer distances logged at steps {missing}")
    dbar = np.mean([layers(metrics[s], "d") for s in range(1, steps + 1)], axis=0).tolist()
    return equal_weights(section_shares(section, share, len(dbar)), dbar)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run", required=True, help="a uniform OPRD run")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--section", default="all", help="a-b, 1-based and inclusive")
    parser.add_argument("--share", type=float, default=0.6, help="loss share of the section")
    args = parser.parse_args()
    share = 1.0 if args.section == "all" else args.share
    weights = static_weights(args.out_dir, args.run, args.steps, args.section, share)
    print("[" + ",".join(f"{w:.4g}" for w in weights) + "]")


if __name__ == "__main__":
    main()

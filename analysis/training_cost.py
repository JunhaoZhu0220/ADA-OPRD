"""Time per step and peak memory of the student update (the report's training-cost table): medians over steps 2-10.

    python analysis/training_cost.py --out-dir $OUT_DIR

Run the three runs on the same GPU type. Memory is the peak during the update minus the memory in use at its start:
the absolute peak also counts vLLM's pool.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

from configs import PAIRS
from run_logs import step_metrics

STEPS = range(2, 11)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    run = PAIRS["deepseek"].run
    print("| Method | Step (s) | Teacher + update (s) | Memory (GiB) |\n|---|---|---|---|")
    for label, name in (("OPRD, all 28 layers", "timing_uniform"), ("OPRD, layers 20-28", "timing_deep20_28"),
                        ("OPD, top-16 logits", "opd-s100")):
        if not (args.out_dir / f"{run}-{name}").is_dir():
            continue
        metrics = step_metrics(args.out_dir, f"{run}-{name}")
        steps = [metrics[s] for s in STEPS]
        step = median(m["timing_s/step"] for m in steps)
        update = median(m["timing_s/reward"] + m["timing_s/update_actor"] for m in steps)
        memory = median(m["mem/actor_update_delta_peak_GB"] for m in steps)
        print(f"| {label} | {step:.0f} | {update:.0f} | +{memory:.0f} |")


if __name__ == "__main__":
    main()

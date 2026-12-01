"""Keep the HF weights of every saved checkpoint, but the full training state only of the newest --keep-full.

Older checkpoints keep only actor/huggingface/ and get a SLIM marker; with --keep-hf-every N, those whose step is
not a multiple of N are deleted. The latest checkpoint and any still being written are never touched.

With --drop-evaluated <prefix> --final-step N, a slim checkpoint whose evaluation is done (<prefix><step>/.done) is
deleted too, except step N's; once the run has reached step N, no full training state is kept (no resume is needed),
so only step N's HF weights remain. Safe to run from several jobs at once.

    python jobs/ckpt_slim.py --ckpt-dir <run>/checkpoints [--keep-full 2] [--keep-hf-every 1] [--interval 300] [--once]
        [--drop-evaluated <out>/<run>-val_step --final-step 100]
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path


def slim_once(ckpt_dir: Path, keep_full: int, keep_hf_every: int = 1) -> list[int]:
    latest_file = ckpt_dir / "latest_checkpointed_iteration.txt"
    if not latest_file.exists():
        return []
    latest = int(latest_file.read_text().strip())
    done = sorted(int(d.name.rsplit("_", 1)[1]) for d in ckpt_dir.glob("global_step_*")
                  if int(d.name.rsplit("_", 1)[1]) <= latest)
    slimmed = []
    for step in done[:-keep_full] if keep_full > 0 else done:
        d = ckpt_dir / f"global_step_{step}"
        if keep_hf_every > 1 and step % keep_hf_every != 0 and step != latest:
            shutil.rmtree(d, ignore_errors=True)
            slimmed.append(step)
            continue
        if (d / "SLIM").exists() or not (d / "actor" / "huggingface" / "config.json").exists():
            continue
        for f in (d / "actor").iterdir():
            if f.name != "huggingface":
                shutil.rmtree(f, ignore_errors=True) if f.is_dir() else f.unlink(missing_ok=True)
        (d / "SLIM").write_text("training state removed by jobs/ckpt_slim.py; actor/huggingface kept\n")
        slimmed.append(step)
    return slimmed


def drop_evaluated(ckpt_dir: Path, eval_prefix: str, final_step: int | None) -> list[int]:
    dropped = []
    for d in ckpt_dir.glob("global_step_*"):
        step = int(d.name.rsplit("_", 1)[1])
        if step == final_step or not (d / "SLIM").exists() or not Path(f"{eval_prefix}{step}/.done").exists():
            continue
        shutil.rmtree(d, ignore_errors=True)
        dropped.append(step)
    return sorted(dropped)


def prune(ckpt_dir: Path, keep_full: int, keep_hf_every: int, eval_prefix: str | None,
          final_step: int | None) -> list[int]:
    latest_file = ckpt_dir / "latest_checkpointed_iteration.txt"
    finished = final_step is not None and latest_file.exists() and int(latest_file.read_text().strip()) >= final_step
    changed = slim_once(ckpt_dir, 0 if finished else keep_full, keep_hf_every)
    if eval_prefix:
        changed += drop_evaluated(ckpt_dir, eval_prefix, final_step)
    return sorted(set(changed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", type=Path, required=True)
    ap.add_argument("--keep-full", type=int, default=2)
    ap.add_argument("--keep-hf-every", type=int, default=1)
    ap.add_argument("--interval", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--drop-evaluated", metavar="PREFIX", help="delete slim checkpoints with PREFIX<step>/.done")
    ap.add_argument("--final-step", type=int, help="the run's last step: its HF weights are kept")
    a = ap.parse_args()
    if a.drop_evaluated and a.final_step is None:
        raise SystemExit("--drop-evaluated needs --final-step")
    while True:
        if a.keep_full < 1:
            raise SystemExit("--keep-full must be >= 1: resuming needs the newest full checkpoint")
        if slimmed := prune(a.ckpt_dir, a.keep_full, a.keep_hf_every, a.drop_evaluated, a.final_step):
            print(f"{time.strftime('%H:%M:%S')} slimmed or dropped {slimmed}", flush=True)
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()

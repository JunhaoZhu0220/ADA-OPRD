from __future__ import annotations

import json
import math
import os

from verl.utils import ada_weight_rules as rules

META_KEY = "rep_layer_weights"
PROBE_KEY = "ada_grad_probe"
SAMPLE_KEY = "ada_idx"
RAW_PREFIX = "ada_raw/"
STATE_FILE = "ada_dynamic_weights.json"
DYNAMIC_MODES = tuple(m for m in rules.MODES if m != "uniform")
MODES = rules.MODES

_MODE_KEYS = {
    "equal": ("layer_range", "range_share"),
    "gap": ("tau", "floor"),
    "uncertainty": ("unc_lr",),
    "dwa": ("dwa_temperature",),
    "gradnorm": ("gradnorm_every", "gradnorm_ema"),
    "curriculum": ("curriculum_end_tilt",),
    "outcome": ("outcome_tau", "outcome_floor", "outcome_ema"),
}


class DynamicWeights:
    def __init__(self, mode: str, ema: float, ref_steps: int, tau: float = 0.25, floor: float = 0.25,
                 layer_range: str = "all", range_share: float = 1.0, clip: float = 0.0, cap: float = 0.0,
                 unc_lr: float = 0.3, dwa_temperature: float = 0.05, gradnorm_every: int = 5,
                 gradnorm_ema: float = 0.5, curriculum_end_tilt: float = 2.0, outcome_tau: float = 0.05,
                 outcome_floor: float = 0.25, outcome_ema: float = 0.9):
        self.mode, self.ema, self.ref_steps = mode, float(ema), int(ref_steps)
        self.tau, self.floor = float(tau), float(floor)
        self.layer_range, self.range_share = str(layer_range), float(range_share)
        self.clip, self.cap, self.unc_lr = float(clip), float(cap), float(unc_lr)
        self.dwa_temperature, self.curriculum_end_tilt = float(dwa_temperature), float(curriculum_end_tilt)
        self.gradnorm_every, self.gradnorm_ema = int(gradnorm_every), float(gradnorm_ema)
        self.outcome_tau, self.outcome_floor, self.outcome_ema = float(outcome_tau), float(outcome_floor), float(
            outcome_ema)
        self._validate()
        self.ref_sum: list[float] | None = None
        self.ref_count = 0
        self.dbar: list[float] | None = None
        self.prev_dbar: list[float] | None = None
        self.s = self.m = self.v = None
        self.t = 0
        self.gbar: list[float] | None = None
        self.rho: list[float] | None = None
        self.pending_correct: list[bool] | None = None

    def _validate(self) -> None:
        if self.mode not in DYNAMIC_MODES:
            raise ValueError(f"dynamic layer weights need a mode in {DYNAMIC_MODES}, got {self.mode!r}")
        checks = {
            "0 <= ema < 1": 0 <= self.ema < 1, "ref_steps >= 1": self.ref_steps >= 1,
            "tau > 0": self.tau > 0, "0 <= floor <= 1": 0 <= self.floor <= 1,
            "clip, cap >= 0": self.clip >= 0 and self.cap >= 0, "unc_lr > 0": self.unc_lr > 0,
            "dwa_temperature > 0": self.dwa_temperature > 0, "gradnorm_every >= 1": self.gradnorm_every >= 1,
            "0 <= gradnorm_ema < 1": 0 <= self.gradnorm_ema < 1, "outcome_tau > 0": self.outcome_tau > 0,
            "0 <= outcome_floor <= 1": 0 <= self.outcome_floor <= 1, "0 <= outcome_ema < 1": 0 <= self.outcome_ema < 1,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"dynamic layer weights: need {', '.join(failed)}; got {self.settings()}")
        if self.mode != "equal" and (self.layer_range != "all" or self.range_share != 1.0):
            raise ValueError(f"rep_layer_weighting={self.mode} sets every layer's weight; leave rep_layer_range at "
                             "'all' (only equal takes a section)")

    def settings(self) -> dict:
        keys = _MODE_KEYS.get(self.mode, ())
        if self.mode == "gap":
            keys += tuple(k for k in ("clip", "cap") if getattr(self, k) > 0)
        return {"mode": self.mode, "ema": self.ema, "ref_steps": self.ref_steps, **{k: getattr(self, k) for k in keys}}

    def ref(self) -> list[float]:
        return [x / self.ref_count for x in self.ref_sum]

    def gaps(self) -> list[float] | None:
        if self.dbar is None:
            return None
        return [d / max(r, rules.EPS) for d, r in zip(self.dbar, self.ref())]

    def probe_due(self, step: int) -> bool:
        return self.mode == "gradnorm" and (int(step) - 1) % self.gradnorm_every == 0

    def weights(self, step: int = 1, total_steps: int = 1) -> list[float] | None:
        if self.dbar is None:
            return None
        if self.mode == "equal":
            return rules.equal_weights(rules.section_shares(self.layer_range, self.range_share, len(self.dbar)),
                                       self.dbar)
        if self.mode == "gap":
            return rules.gap_weights(self.gaps(), self.tau, self.floor, self.cap)
        if self.mode == "uncertainty":
            return rules.kendall_weights(self.s, self.dbar)
        if self.mode == "gradnorm":
            return None if self.gbar is None else rules.gradnorm_weights(self.gbar, self.dbar)
        return rules.equal_weights(self._shares(step, total_steps), self.dbar)

    def _shares(self, step: int, total_steps: int) -> list[float]:
        n = len(self.dbar)
        if self.mode == "dwa":
            return rules.dwa_shares(self.dbar, self.prev_dbar, self.dwa_temperature)
        if self.mode == "curriculum":
            return rules.curriculum_shares(n, step, total_steps, self.curriculum_end_tilt)
        return rules.outcome_shares(self.rho, self.outcome_tau, self.outcome_floor) or [1.0 / n] * n

    def update(self, step_d: list[float]) -> None:
        if self.ref_sum is not None and len(step_d) != len(self.ref_sum):
            raise ValueError(f"step_d has {len(step_d)} layers, the reference {len(self.ref_sum)}")
        if self.mode == "uncertainty":
            self._kendall_step(step_d)
        if self.ref_count < self.ref_steps:
            self.ref_sum = list(step_d) if self.ref_sum is None else [a + b for a, b in zip(self.ref_sum, step_d)]
            self.ref_count += 1
            if self.ref_count == self.ref_steps:
                self.dbar = self.ref()
            return
        x = rules.clip_step(step_d, self.dbar, self.clip) if self.mode == "gap" else list(step_d)
        self.prev_dbar = self.dbar
        self.dbar = [self.ema * a + (1.0 - self.ema) * b for a, b in zip(self.dbar, x)]

    def _kendall_step(self, step_d: list[float]) -> None:
        if self.s is None:
            n = len(step_d)
            self.s, self.m, self.v = [math.log(n)] * n, [0.0] * n, [0.0] * n
        self.t += 1
        self.s, self.m, self.v = rules.kendall_adam_step(self.s, self.m, self.v, self.t, step_d, self.unc_lr)

    def observe_grad_norms(self, g: list[float]) -> bool:
        if not all(math.isfinite(x) and x > 0 for x in g):
            return False
        a = self.gradnorm_ema
        self.gbar = list(g) if self.gbar is None else [a * x + (1.0 - a) * y for x, y in zip(self.gbar, g)]
        return True

    def observe_outcomes(self, sample_d: list[list[float]], correct: list[bool]) -> None:
        rho = rules.layer_outcome_correlations(sample_d, correct)
        if rho is None:
            return
        a = self.outcome_ema
        self.rho = rho if self.rho is None else [a * x + (1.0 - a) * y for x, y in zip(self.rho, rho)]

    def state_dict(self) -> dict:
        return {"settings": self.settings(), "ref_sum": self.ref_sum, "ref_count": self.ref_count, "dbar": self.dbar,
                "prev_dbar": self.prev_dbar, "s": self.s, "m": self.m, "v": self.v, "t": self.t,
                "gbar": self.gbar, "rho": self.rho}

    def load_state_dict(self, state: dict) -> None:
        if state["settings"] != self.settings():
            raise ValueError(f"dynamic weight settings changed since the checkpoint: now {self.settings()}, "
                             f"saved {state['settings']}")
        self.ref_sum, self.ref_count, self.dbar = state["ref_sum"], state["ref_count"], state["dbar"]
        self.prev_dbar, self.gbar, self.rho = state.get("prev_dbar"), state.get("gbar"), state.get("rho")
        self.s, self.m, self.v, self.t = state.get("s"), state.get("m"), state.get("v"), state.get("t", 0)


_CONFIG_KEYS = {
    "tau": ("rep_gap_tau", 0.25), "floor": ("rep_gap_floor", 0.25), "layer_range": ("rep_layer_range", "all"),
    "range_share": ("rep_layer_range_share", 1.0), "clip": ("rep_gap_clip", 0.0), "cap": ("rep_gap_cap", 0.0),
    "unc_lr": ("rep_unc_lr", 0.3), "dwa_temperature": ("rep_dwa_temp", 0.05),
    "gradnorm_every": ("rep_gradnorm_every", 5), "gradnorm_ema": ("rep_gradnorm_ema", 0.5),
    "curriculum_end_tilt": ("rep_curriculum_end_tilt", 2.0), "outcome_tau": ("rep_outcome_tau", 0.05),
    "outcome_floor": ("rep_outcome_floor", 0.25), "outcome_ema": ("rep_outcome_ema", 0.9),
}


def dynamic_weights(trainer) -> DynamicWeights | None:
    if not hasattr(trainer, "_ada_weights"):
        actor = trainer.config.actor_rollout_ref.actor
        mode = str(actor.get("rep_layer_weighting", "uniform"))
        if mode not in MODES:
            raise ValueError(f"rep_layer_weighting must be one of {MODES}, got {mode!r}")
        kwargs = {arg: actor.get(key, default) for arg, (key, default) in _CONFIG_KEYS.items()}
        trainer._ada_weights = None if mode == "uniform" else DynamicWeights(
            mode, actor.get("rep_weight_ema", 0.9), actor.get("rep_weight_ref_steps", 4), **kwargs)
    return trainer._ada_weights


def grade_batch(trainer, batch) -> list[bool]:
    from verl.utils.ada_rollout_log import grade

    responses = trainer.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
    truths = [str(rm["ground_truth"]) for rm in batch.non_tensor_batch["reward_model"]]
    return [grade(r, g)[1] for r, g in zip(responses, truths, strict=True)]


def before_update(trainer, batch, grader=grade_batch) -> None:
    dyn = dynamic_weights(trainer)
    if dyn is None:
        batch.meta_info[META_KEY] = None
        return
    batch.meta_info[META_KEY] = dyn.weights(step=trainer.global_steps, total_steps=trainer.total_training_steps)
    if dyn.mode == "gradnorm":
        batch.meta_info[PROBE_KEY] = dyn.probe_due(trainer.global_steps)
    if dyn.mode == "outcome":
        import numpy as np

        dyn.pending_correct = [bool(c) for c in grader(trainer, batch)]
        batch.non_tensor_batch[SAMPLE_KEY] = np.arange(len(dyn.pending_correct))


def _first_text(value):
    while isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("empty ada_raw payload")
        value = value[0]
    return value


def split_raw(metrics: dict) -> tuple[dict, dict]:
    raw = {k[len(RAW_PREFIX):]: json.loads(_first_text(v)) for k, v in metrics.items() if k.startswith(RAW_PREFIX)}
    return raw, {k: v for k, v in metrics.items() if not k.startswith(RAW_PREFIX)}


def _layer_series(metrics: dict, prefix: str) -> list[float]:
    return [float(metrics[k]) for k in sorted(k for k in metrics if k.startswith(prefix))]


def _observe_samples(dyn: DynamicWeights, raw: dict) -> None:
    samples = raw.get("samples")
    if samples is None or dyn.pending_correct is None:
        raise RuntimeError("rep_layer_weighting=outcome but the actor reported no per-rollout distances")
    rows = dict(zip(samples["idx"], samples["d"]))
    if sorted(rows) != list(range(len(dyn.pending_correct))):
        raise RuntimeError(f"per-rollout distances cover rows {sorted(rows)}, the batch has "
                           f"{len(dyn.pending_correct)}")
    dyn.observe_outcomes([rows[i] for i in range(len(rows))], dyn.pending_correct)
    dyn.pending_correct = None


def after_update(trainer, actor_metrics: dict, raw: dict | None = None) -> dict:
    dyn = dynamic_weights(trainer)
    if dyn is None:
        return {}
    step_d = _layer_series(actor_metrics, "rep_layer/step_d/")
    if not step_d:
        raise RuntimeError(f"rep_layer_weighting={dyn.mode} but the actor reported no rep_layer/step_d/* metrics")
    dyn.update(step_d)
    if dyn.mode == "gradnorm":
        g = _layer_series(actor_metrics, "rep_layer/step_g/")
        if g and not dyn.observe_grad_norms(g):
            print(f"ADA-OPRD: GradNorm probe at step {trainer.global_steps} dropped (norms {g})", flush=True)
    if dyn.mode == "outcome":
        _observe_samples(dyn, raw or {})
    out = {"rep_layer/weight_ref_count": float(dyn.ref_count)}
    series = {"g": dyn.gaps() if dyn.mode == "gap" else None, "kendall_s": dyn.s, "gbar": dyn.gbar, "rho": dyn.rho}
    for name, values in series.items():
        for i, x in enumerate(values or []):
            out[f"rep_layer/{name}/{i + 1:02d}"] = x
    return out


def save(trainer, folder: str) -> None:
    dyn = dynamic_weights(trainer)
    if dyn is not None:
        with open(os.path.join(folder, STATE_FILE), "w") as f:
            json.dump(dyn.state_dict(), f)


def load(trainer, folder: str) -> None:
    dyn = dynamic_weights(trainer)
    if dyn is None:
        return
    path = os.path.join(folder, STATE_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(f"rep_layer_weighting={dyn.mode} resumes from {folder}, which has no {STATE_FILE}")
    with open(path) as f:
        dyn.load_state_dict(json.load(f))
    print(f"ADA-OPRD: dynamic layer weights restored from {path} (ref_count={dyn.ref_count})")

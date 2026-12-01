from __future__ import annotations

import math
from collections.abc import Sequence

EPS = 1e-12
MODES = ("uniform", "equal", "gap", "uncertainty", "dwa", "gradnorm", "curriculum", "outcome")
SHARE_MODES = ("dwa", "curriculum", "outcome")


def section_shares(layer_range: str, share: float, n: int) -> list[float]:
    share = float(share)
    if str(layer_range) == "all":
        if share != 1.0:
            raise ValueError(f"rep_layer_range_share={share} needs a section rep_layer_range, not 'all'")
        return [1.0 / n] * n
    try:
        lo, hi = (int(x) for x in str(layer_range).split("-"))
    except ValueError:
        raise ValueError(f"rep_layer_range must be 'all' or 'a-b', got {layer_range!r}") from None
    if not 1 <= lo <= hi <= n:
        raise ValueError(f"rep_layer_range {layer_range!r} outside the {n} aligned layers")
    inside = hi - lo + 1
    if not 0.0 < share <= 1.0 or (share < 1.0 and inside == n):
        raise ValueError(f"rep_layer_range_share={share} must be in (0, 1], and 1 when the section is every layer")
    outside = (1.0 - share) / max(n - inside, 1)
    return [share / inside if lo <= i + 1 <= hi else outside for i in range(n)]


def parse_layer_spec(spec: str | int) -> list[int]:
    text = str(spec).strip()
    try:
        if "-" in text:
            lo, hi = (int(x) for x in text.split("-"))
            blocks = list(range(lo, hi + 1))
        else:
            blocks = [int(x) for x in text.split("+")]
    except ValueError:
        raise ValueError(f"rep_distillation_layers must be last/all/even/odd, 'a-b' or 'i+j+k', got {spec!r}") from None
    if not blocks or blocks[0] < 1 or any(b <= a for a, b in zip(blocks, blocks[1:])):
        raise ValueError(f"rep_distillation_layers {spec!r}: need ascending block numbers >= 1")
    return blocks


def softmax(x: Sequence[float]) -> list[float]:
    top = max(x)
    e = [math.exp(v - top) for v in x]
    total = sum(e)
    return [v / total for v in e]


def equal_weights(shares: Sequence[float], dbar: Sequence[float]) -> list[float]:
    mean = sum(dbar) / len(dbar)
    return [p * mean / max(d, EPS) for p, d in zip(shares, dbar, strict=True)]


def rescale_to_uniform_total(raw: Sequence[float], dbar: Sequence[float]) -> list[float]:
    total = sum(r * d for r, d in zip(raw, dbar, strict=True))
    c = (sum(dbar) / len(dbar)) / max(total, EPS)
    return [c * r for r in raw]


def clip_step(step_d: Sequence[float], dbar: Sequence[float], clip: float) -> list[float]:
    if clip <= 0:
        return list(step_d)
    return [min(x, clip * d) for x, d in zip(step_d, dbar, strict=True)]


def gap_weights(gaps: Sequence[float], tau: float, floor: float, cap: float = 0.0) -> list[float]:
    g = [min(x, cap) for x in gaps] if cap > 0 else list(gaps)
    n = len(g)
    return [floor / n + (1.0 - floor) * p for p in softmax([x / tau for x in g])]


def dwa_shares(dbar: Sequence[float], prev: Sequence[float] | None, temperature: float) -> list[float]:
    if prev is None:
        return [1.0 / len(dbar)] * len(dbar)
    return softmax([d / max(p, EPS) / temperature for d, p in zip(dbar, prev, strict=True)])


def curriculum_shares(n: int, step: int, total_steps: int, end_tilt: float) -> list[float]:
    if n == 1:
        return [1.0]
    frac = 0.0 if total_steps <= 1 else min(max((step - 1) / (total_steps - 1), 0.0), 1.0)
    beta = end_tilt * (2.0 * frac - 1.0)
    return softmax([beta * (-1.0 + 2.0 * i / (n - 1)) for i in range(n)])


def pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= EPS or syy <= EPS:
        return None
    return sxy / math.sqrt(sxx * syy)


def layer_outcome_correlations(sample_d: Sequence[Sequence[float]], correct: Sequence[bool]) -> list[float] | None:
    y = [1.0 if c else 0.0 for c in correct]
    if len(set(y)) < 2:
        return None
    n = len(sample_d[0])
    rho = [pearson([-row[layer] for row in sample_d], y) for layer in range(n)]
    return [0.0 if r is None else r for r in rho]


def outcome_shares(rho: Sequence[float] | None, tau: float, floor: float) -> list[float] | None:
    if rho is None:
        return None
    n = len(rho)
    return [floor / n + (1.0 - floor) * p for p in softmax([r / tau for r in rho])]


def kendall_adam_step(s: Sequence[float], m: Sequence[float], v: Sequence[float], t: int, step_d: Sequence[float],
                      lr: float, beta1: float = 0.9, beta2: float = 0.999,
                      eps: float = 1e-8) -> tuple[list[float], list[float], list[float]]:
    grad = [1.0 - math.exp(-a) * d for a, d in zip(s, step_d, strict=True)]
    m = [beta1 * a + (1 - beta1) * g for a, g in zip(m, grad)]
    v = [beta2 * a + (1 - beta2) * g * g for a, g in zip(v, grad)]
    s = [a - lr * (mi / (1 - beta1 ** t)) / (math.sqrt(vi / (1 - beta2 ** t)) + eps)
         for a, mi, vi in zip(s, m, v)]
    return s, m, v


def kendall_weights(s: Sequence[float], dbar: Sequence[float]) -> list[float]:
    return rescale_to_uniform_total([math.exp(-a) for a in s], dbar)


def gradnorm_weights(gbar: Sequence[float], dbar: Sequence[float]) -> list[float]:
    return rescale_to_uniform_total([1.0 / max(g, EPS) for g in gbar], dbar)

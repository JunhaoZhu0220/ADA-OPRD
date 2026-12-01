from __future__ import annotations

import json

import torch
import torch.distributed as dist
import torch.nn.functional as F
from verl.utils import ada_weight_rules as rules


class StepTracker:
    def __init__(self):
        self._reset()

    def _reset(self) -> None:
        self._d_sum: torch.Tensor | None = None
        self._count = 0
        self._g_sum: torch.Tensor | None = None
        self._g_count = 0
        self._sample_idx: list[int] = []
        self._sample_d: list[list[float]] = []

    def add_distances(self, d: torch.Tensor) -> None:
        d = d.detach().double().cpu()
        self._d_sum = d if self._d_sum is None else self._d_sum + d
        self._count += 1

    def add_grad_norms(self, g: torch.Tensor) -> None:
        g = g.detach().double().cpu()
        self._g_sum = g if self._g_sum is None else self._g_sum + g
        self._g_count += 1

    def add_samples(self, idx, rows: torch.Tensor) -> None:
        self._sample_idx.extend(int(i) for i in idx)
        self._sample_d.extend(rows.detach().double().cpu().tolist())

    def end_step(self, weighting: str) -> dict:
        if self._d_sum is None:
            return {}
        n = self._d_sum.numel()
        parts = [self._d_sum]
        if weighting == "gradnorm":
            g = self._g_sum if self._g_sum is not None else torch.zeros(n, dtype=torch.float64)
            parts += [g, torch.tensor([float(self._g_count)], dtype=torch.float64)]
        stats = torch.cat(parts + [torch.tensor([float(self._count)], dtype=torch.float64)])
        distributed = dist.is_available() and dist.is_initialized()
        if distributed:
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
            stats = stats.to(device)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            stats = stats.cpu()
        step_d = (stats[:n] / stats[-1].clamp_min(1.0)).tolist()
        metrics = {f"rep_layer/step_d/{i + 1:02d}": v for i, v in enumerate(step_d)}
        if weighting == "gradnorm" and stats[2 * n] > 0:
            for i, v in enumerate((stats[n:2 * n] / stats[2 * n]).tolist()):
                metrics[f"rep_layer/step_g/{i + 1:02d}"] = v
        if weighting == "outcome":
            metrics["ada_raw/samples"] = json.dumps(self._gather_samples(distributed))
        self._reset()
        return metrics

    def _gather_samples(self, distributed: bool) -> dict:
        local = {"idx": self._sample_idx, "d": self._sample_d}
        if not distributed:
            return local
        parts = [None] * dist.get_world_size()
        dist.all_gather_object(parts, local)
        return {"idx": [i for p in parts for i in p["idx"]], "d": [row for p in parts for row in p["d"]]}


def _token_mean(per_token: torch.Tensor, position_mask: torch.Tensor | None, loss_agg_mode: str) -> torch.Tensor:
    from verl.trainer.ppo.core_algos import agg_loss

    if position_mask is None:
        position_mask = torch.ones_like(per_token)
    return agg_loss(per_token, position_mask, loss_agg_mode)


def layer_weights(layer_range: str, share: float, n: int, device, dtype) -> torch.Tensor:
    return torch.tensor(rules.section_shares(layer_range, share, n), device=device, dtype=dtype)


def ada_begin_step(actor, meta_info: dict) -> None:
    actor._ada_layer_weights = meta_info.get("rep_layer_weights")
    actor._ada_grad_probe = bool(meta_info.get("ada_grad_probe", False))


def _tracker(actor) -> StepTracker:
    tracker = getattr(actor, "_ada_step_tracker", None)
    if tracker is None:
        tracker = actor._ada_step_tracker = StepTracker()
    return tracker


def _student_grad_norm(actor) -> torch.Tensor:
    module = actor.actor_module
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    if isinstance(module, FSDP):
        return module.clip_grad_norm_(max_norm=float("inf"))
    try:
        from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
    except ImportError:
        FSDPModule = None
    if FSDPModule is not None and isinstance(module, FSDPModule):
        return fsdp2_clip_grad_norm_(module.parameters(), max_norm=float("inf"))
    return torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=float("inf"))


def ada_grad_probe(actor, micro_batch) -> None:
    from verl.utils.rep_distillation import (
        build_compact_rep_distillation_position_mask,
        compact_response_repr_by_positions,
    )

    actor._ada_grad_probe = False
    cfg = actor.config
    positions = str(cfg.get("rep_distillation_positions", "last"))
    if positions not in ("last_k", "first_k"):
        raise ValueError(f"the GradNorm probe needs rep_distillation_positions last_k or first_k, got {positions!r}")
    last_k, first_k = int(cfg.get("rep_distillation_last_k", 32)), int(cfg.get("rep_distillation_first_k", 50))
    if torch.cuda.is_available():
        from verl.utils.device import get_device_id

        micro_batch = micro_batch.to(get_device_id())
    inputs = {k: v[:1] for k, v in {**micro_batch.batch, **micro_batch.non_tensor_batch}.items()}
    teacher = inputs["teacher_last_hidden_repr"].detach()
    mask = build_compact_rep_distillation_position_mask(inputs["response_mask"], positions, last_k, first_k)
    l2 = bool(cfg.get("rep_l2_normalize", False))
    agg = cfg.get("loss_agg_mode", "token-mean")
    norms = []
    for layer in range(teacher.size(1)):
        student = actor._forward_response_hidden_repr(inputs)
        if student.shape != teacher.shape:
            student, _ = compact_response_repr_by_positions(student, inputs["response_mask"], positions, last_k,
                                                            first_k)
        if student.shape != teacher.shape:
            raise ValueError(f"the GradNorm probe needs teacher and student of the same depth and width, got "
                             f"{tuple(teacher.shape)} and {tuple(student.shape)}")
        s_l, t_l = student[:, layer], teacher[:, layer]
        if l2:
            s_l, t_l = F.normalize(s_l, p=2, dim=-1), F.normalize(t_l, p=2, dim=-1)
        _token_mean(((s_l - t_l) ** 2).mean(-1), mask, agg).backward()
        norms.append(_student_grad_norm(actor).detach().float().cpu())
        actor.actor_optimizer.zero_grad()
    _tracker(actor).add_grad_norms(torch.stack(norms))


def _per_sample_distances(per_token: list[torch.Tensor], position_mask: torch.Tensor | None) -> torch.Tensor:
    with torch.no_grad():
        mask = torch.ones_like(per_token[0]) if position_mask is None else position_mask.to(per_token[0].dtype)
        counts = mask.sum(-1).clamp_min(1.0)
        return torch.stack([(x.detach() * mask).sum(-1) / counts for x in per_token], dim=1)


def ada_rep_loss(
    actor,
    student_repr: torch.Tensor,
    teacher_repr: torch.Tensor,
    position_mask: torch.Tensor | None,
    loss_agg_mode: str,
    num_layers: int | None,
    metrics: dict,
) -> torch.Tensor:
    from verl.utils.rep_distillation import align_teacher_layers_to_student, multi_layer_normalized_mse_loss

    cfg = actor.config
    l2 = bool(cfg.get("rep_l2_normalize", False))
    layer_range = cfg.get("rep_layer_range", "all")
    range_share = cfg.get("rep_layer_range_share", 1.0)
    weighting = str(cfg.get("rep_layer_weighting", "uniform"))
    if weighting not in rules.MODES:
        raise ValueError(f"rep_layer_weighting must be one of {rules.MODES}, got {weighting!r}")
    if student_repr.dim() != 4 or not num_layers:
        if not l2 or str(layer_range) != "all" or float(range_share) != 1.0 or weighting != "uniform":
            raise ValueError("ADA layer loss needs multi-layer (B, L, T, D) representations")
        return multi_layer_normalized_mse_loss(student_repr, teacher_repr, position_mask=position_mask,
                                               loss_agg_mode=loss_agg_mode, num_layers=num_layers)

    student_repr, teacher_repr = align_teacher_layers_to_student(student_repr, teacher_repr)
    teacher = teacher_repr.detach()
    n = student_repr.size(1)
    s_vec = F.normalize(student_repr, p=2, dim=-1) if l2 else student_repr
    t_vec = F.normalize(teacher, p=2, dim=-1) if l2 else teacher
    per_token = [((s_vec[:, i] - t_vec[:, i]) ** 2).mean(-1) for i in range(n)]
    d = torch.stack([_token_mean(x, position_mask, loss_agg_mode) for x in per_token])
    with torch.no_grad():
        m = torch.stack([_token_mean((teacher[:, i].float() ** 2).mean(-1), position_mask, loss_agg_mode)
                         for i in range(n)])

    if weighting != "uniform":
        _tracker(actor).add_distances(d)
    if weighting == "outcome":
        idx = getattr(actor, "_ada_micro_idx", None)
        if idx is None or len(idx) != student_repr.size(0):
            raise RuntimeError("rep_layer_weighting=outcome needs the batch row ada_idx of every rollout")
        _tracker(actor).add_samples(idx, _per_sample_distances(per_token, position_mask))
    w = layer_weights(layer_range, range_share, n, d.device, d.dtype)
    fixed = cfg.get("rep_layer_weights", None)
    if fixed is not None:
        if str(layer_range) != "all" or float(range_share) != 1.0 or weighting != "uniform":
            raise ValueError("rep_layer_weights sets every layer's weight; leave rep_layer_range at 'all' and "
                             "rep_layer_weighting at 'uniform'")
        fixed = [float(x) for x in fixed]
        if len(fixed) != n or min(fixed) < 0:
            raise ValueError(f"rep_layer_weights needs {n} non-negative weights, got {fixed}")
        w = torch.tensor(fixed, device=d.device, dtype=d.dtype)
    if weighting != "uniform":
        if weighting != "equal" and (str(layer_range) != "all" or float(range_share) != 1.0):
            raise ValueError(f"rep_layer_weighting={weighting} sets every layer's weight; leave rep_layer_range at "
                             "'all'")
        given = getattr(actor, "_ada_layer_weights", None)
        if given is not None:
            if len(given) != n:
                raise ValueError(f"{len(given)} dynamic weights for {n} aligned layers")
            w = torch.tensor(given, device=d.device, dtype=d.dtype)
    loss = (w * d).sum()

    values = torch.stack([d.detach().double(), m.double(), w.double()]).cpu().tolist()
    for name, row in zip(("d", "m", "w"), values):
        for i, v in enumerate(row):
            metrics[f"rep_layer/{name}/{i + 1:02d}"] = v
    return loss


def ada_end_step(actor) -> dict:
    return _tracker(actor).end_step(str(actor.config.get("rep_layer_weighting", "uniform")))

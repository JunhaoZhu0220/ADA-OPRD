from __future__ import annotations

import json
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from check_common import FakeActor, batch, distances
from verl.utils import ada_dynamic_weights as adw
from verl.utils.ada_layer_loss import ada_begin_step, ada_end_step, ada_grad_probe, ada_rep_loss
from verl.utils.rep_distillation import build_compact_rep_distillation_position_mask, multi_layer_normalized_mse_loss
from verl.workers.config.actor import ActorConfig


def check_layer_loss() -> None:
    s4, t4, pmask, d = batch()
    ref = multi_layer_normalized_mse_loss(s4, t4, position_mask=pmask, loss_agg_mode="token-mean", num_layers=3)
    l2_default = ActorConfig.__dataclass_fields__["rep_l2_normalize"].default
    assert l2_default is False, f"rep_l2_normalize defaults to {l2_default}"
    got = ada_rep_loss(FakeActor(), s4, t4, pmask, "token-mean", 3, {})
    assert torch.allclose(ref, got, atol=1e-6), (ref, got)
    plain = ada_rep_loss(FakeActor(), s4, t4, pmask, "token-mean", 3, {})
    assert torch.allclose(plain, d.mean(), atol=1e-6), (plain, d.mean())
    unit = [torch.nn.functional.normalize(x, dim=-1) for x in (s4, t4)]
    l2 = ada_rep_loss(FakeActor(rep_l2_normalize=True), s4, t4, pmask, "token-mean", 3, {})
    assert torch.allclose(l2, distances(*unit, pmask).mean(), atol=1e-6), l2
    logged = {}
    section = ada_rep_loss(FakeActor(rep_layer_range="2-3"), s4, t4, pmask, "token-mean", 3, logged)
    assert torch.allclose(section, d[1:].mean(), atol=1e-6), (section, d[1:].mean())
    assert logged["rep_layer/w/01"] == 0 and abs(logged["rep_layer/w/02"] - 0.5) < 1e-6
    logged = {}
    focus = ada_rep_loss(FakeActor(rep_layer_range="2-3", rep_layer_range_share=0.6), s4, t4, pmask, "token-mean", 3,
                         logged)
    want = 0.4 * d[0] + 0.3 * d[1] + 0.3 * d[2]
    assert torch.allclose(focus, want, atol=1e-6), (focus, want)
    assert abs(logged["rep_layer/w/01"] - 0.4) < 1e-6 and abs(logged["rep_layer/w/03"] - 0.3) < 1e-6
    logged = {}
    fixed = ada_rep_loss(FakeActor(rep_layer_weights=[2.0, 0.5, 0.0]), s4, t4, pmask,
                         "token-mean", 3, logged)
    assert torch.allclose(fixed, 2 * d[0] + 0.5 * d[1], atol=1e-6), (fixed, 2 * d[0] + 0.5 * d[1])
    assert logged["rep_layer/w/01"] == 2.0 and logged["rep_layer/w/03"] == 0.0
    bad_cfgs = [dict(rep_layer_range=r) for r in ("0-2", "2-4", "3-2", "2")] + [
        dict(rep_layer_range="2-3", rep_layer_range_share=s) for s in (0.0, 1.5)] + [
        dict(rep_layer_range="1-3", rep_layer_range_share=0.6), dict(rep_layer_range_share=0.6)] + [
        dict(rep_layer_weights=[1.0, 1.0]), dict(rep_layer_weights=[1.0, -1.0, 1.0]),
        dict(rep_layer_weights=[1.0, 1.0, 1.0], rep_layer_range="2-3"),
        dict(rep_layer_weights=[1.0, 1.0, 1.0], rep_layer_weighting="gap"),
        dict(rep_layer_weights=[1.0, 1.0, 1.0], rep_layer_weighting="equal"), dict(rep_layer_weighting="gaps"),
        dict(rep_layer_weighting="gap", rep_layer_range="2-3")]
    for bad in bad_cfgs:
        try:
            ada_rep_loss(FakeActor(**bad), s4, t4, pmask, "token-mean", 3, {})
        except ValueError:
            continue
        raise AssertionError(f"layer weighting {bad} accepted")
    print("ADA layer loss check: vanilla-equal default, plain MSE, layer sections, emphasis and fixed weights OK")


def trainer_with(**actor_cfg):
    return SimpleNamespace(config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(actor=actor_cfg)))


def check_dynamic_state() -> None:
    gw = adw.DynamicWeights("gap", ema=0.5, ref_steps=2, tau=0.25, floor=0.25)
    assert gw.weights() is None
    gw.update([1.0, 2.0, 4.0])
    assert gw.weights() is None
    gw.update([3.0, 2.0, 4.0])
    assert all(abs(x - 1 / 3) < 1e-12 for x in gw.weights()), gw.weights()
    gw.update([1.0, 2.0, 2.0])
    g = gw.gaps()
    assert all(abs(a - b) < 1e-12 for a, b in zip(g, [0.75, 1.0, 0.75])), g
    e = [np.exp(x / 0.25) for x in g]
    want_w = [0.25 / 3 + 0.75 * x / sum(e) for x in e]
    assert all(abs(a - b) < 1e-12 for a, b in zip(gw.weights(), want_w)) and abs(sum(gw.weights()) - 1) < 1e-12
    ew = adw.DynamicWeights("equal", ema=0.5, ref_steps=2)
    ew.update([1.0, 2.0, 4.0])
    assert ew.weights() is None
    ew.update([3.0, 2.0, 4.0])
    assert all(abs(a - b) < 1e-12 for a, b in zip(ew.weights(), [4 / 9, 4 / 9, 2 / 9])), ew.weights()
    ew.update([1.0, 2.0, 2.0])
    terms = [w * x for w, x in zip(ew.weights(), ew.dbar)]
    assert all(abs(t - 13 / 18) < 1e-12 for t in terms), terms
    sw = adw.DynamicWeights("equal", ema=0.5, ref_steps=1, layer_range="2-3", range_share=0.6)
    sw.update([2.0, 2.0, 4.0])
    terms = [w * x for w, x in zip(sw.weights(), sw.dbar)]
    assert all(abs(a - b) < 1e-12 for a, b in zip(terms, [0.4 * 8 / 3, 0.3 * 8 / 3, 0.3 * 8 / 3])), terms
    for mode, dyn, extra in (("gap", gw, {"rep_gap_tau": 0.25, "rep_gap_floor": 0.25}), ("equal", ew, {})):
        trainer = trainer_with(rep_layer_weighting=mode, rep_weight_ema=0.5, rep_weight_ref_steps=2, **extra)
        adw.dynamic_weights(trainer).load_state_dict(json.loads(json.dumps(dyn.state_dict())))
        with tempfile.TemporaryDirectory() as tmp:
            adw.save(trainer, tmp)
            trainer2 = SimpleNamespace(config=trainer.config)
            adw.load(trainer2, tmp)
            assert adw.dynamic_weights(trainer2).weights() == dyn.weights(), f"{mode} state not restored"
            try:
                adw.load(trainer_with(rep_layer_weighting=mode, rep_weight_ema=0.9, rep_weight_ref_steps=2, **extra),
                         tmp)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{mode} state restored under other settings")
    assert adw.dynamic_weights(trainer_with()) is None
    for bad in ({"rep_layer_weighting": "gaps"}, {"rep_layer_weighting": "gap", "rep_layer_range": "1-2"},
                {"rep_layer_weighting": "equal", "rep_weight_ref_steps": 0}):
        try:
            adw.dynamic_weights(trainer_with(**bad))
        except ValueError:
            continue
        raise AssertionError(f"dynamic weight config {bad} accepted")
    print("dynamic weights check: reference, EMA, equal share (with a section), gap softmax, save/restore OK")


def check_actor_weights() -> None:
    s4, t4, pmask, d = batch()
    for mode in ("equal", "gap"):
        a = FakeActor(rep_layer_weighting=mode)
        a._ada_layer_weights = None
        logged = {}
        first = ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, logged)
        assert torch.allclose(first, d.mean(), atol=1e-6) and abs(logged["rep_layer/w/02"] - 1 / 3) < 1e-6
        a._ada_layer_weights = [0.5, 0.3, 0.2]
        logged = {}
        second = ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, logged)
        want = 0.5 * d[0] + 0.3 * d[1] + 0.2 * d[2]
        assert torch.allclose(second, want, atol=1e-6) and abs(logged["rep_layer/w/01"] - 0.5) < 1e-6
        step_metrics = ada_end_step(a)
        assert all(abs(step_metrics[f"rep_layer/step_d/{i + 1:02d}"] - d[i].item()) < 1e-6 for i in range(3))
        a._ada_layer_weights = [0.5, 0.5]
        try:
            ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, {})
        except ValueError:
            pass
        else:
            raise AssertionError(f"2 {mode} weights for 3 layers accepted")
    a = FakeActor(rep_layer_weighting="equal", rep_layer_range="2-3")
    a._ada_layer_weights = None
    section = ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, {})
    assert torch.allclose(section, d[1:].mean(), atol=1e-6), (section, d[1:].mean())
    u = FakeActor()
    ada_rep_loss(u, s4, t4, pmask, "token-mean", 3, {})
    assert not any(k.startswith("rep_layer/step_d/") for k in ada_end_step(u))
    for mode in ("uncertainty", "dwa", "gradnorm", "curriculum", "outcome"):
        a = FakeActor(rep_layer_weighting=mode)
        ada_begin_step(a, {"rep_layer_weights": [0.5, 0.3, 0.2]})
        a._ada_micro_idx = np.array([0, 1])
        got = ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, {})
        assert torch.allclose(got, 0.5 * d[0] + 0.3 * d[1] + 0.2 * d[2], atol=1e-6), mode
        assert "rep_layer/step_d/03" in ada_end_step(a), mode
    one = ada_rep_loss(FakeActor(), s4[:, 2:], t4[:, 2:], pmask, "token-mean", 1, {})
    assert torch.allclose(one, d[2], atol=1e-6), (one, d[2])
    a = FakeActor(rep_layer_weighting="outcome")
    ada_begin_step(a, {"rep_layer_weights": None})
    a._ada_micro_idx = np.array([7, 5])
    ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, {})
    payload = json.loads(ada_end_step(a)["ada_raw/samples"])
    rows = torch.tensor(payload["d"], dtype=torch.float64)
    want = torch.stack([((((s4[:, i] - t4[:, i]) ** 2).mean(-1) * pmask).sum(-1) / pmask.sum(-1)) for i in range(3)], 1)
    assert payload["idx"] == [7, 5] and torch.allclose(rows.float(), want, atol=1e-5), (payload, want)
    a._ada_micro_idx = None
    try:
        ada_rep_loss(a, s4, t4, pmask, "token-mean", 3, {})
    except RuntimeError:
        pass
    else:
        raise AssertionError("outcome weighting without rollout rows accepted")
    print("actor check: weights as sent, step_d, one layer, per-rollout rows OK")


class ToyStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(3))

    def forward(self, x):
        hs = []
        for block in self.blocks:
            x = torch.tanh(block(x))
            hs.append(x)
        return torch.stack(hs, dim=1)


class ProbeActor(FakeActor):
    def _forward_response_hidden_repr(self, inputs):
        self.forwards += 1
        return self.actor_module(inputs["x"])


class FakeMicroBatch:
    def __init__(self, batch):
        self.batch, self.non_tensor_batch = batch, {}

    def to(self, device):
        return self


def check_grad_probe() -> None:
    s4, t4, pmask, d = batch()
    torch.manual_seed(1)
    a = ProbeActor(rep_layer_weighting="gradnorm", rep_distillation_positions="last_k",
                   rep_distillation_last_k=5, rep_distillation_first_k=5, loss_agg_mode="token-mean")
    a.forwards, a.actor_module = 0, ToyStudent()
    a.actor_optimizer = torch.optim.SGD(a.actor_module.parameters(), lr=0.0)
    rmask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
    mb = FakeMicroBatch({"x": torch.randn(2, 5, 4), "teacher_last_hidden_repr": t4, "response_mask": rmask})
    ada_begin_step(a, {"rep_layer_weights": None, "ada_grad_probe": True})
    ada_grad_probe(a, mb)
    assert a.forwards == 3 and not a._ada_grad_probe
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in a.actor_module.parameters()), "grads left"
    ada_rep_loss(a, a.actor_module(mb.batch["x"]), t4, rmask, "token-mean", 3, {})
    report = ada_end_step(a)
    cmask = build_compact_rep_distillation_position_mask(rmask[:1], "last_k", 5, 5)
    for i in range(3):
        a.actor_module.zero_grad()
        d_i = (((a.actor_module(mb.batch["x"][:1])[:, i] - t4[:1, i]) ** 2).mean(-1) * cmask).sum() / cmask.sum()
        d_i.backward()
        want = torch.sqrt(sum((p.grad ** 2).sum() for p in a.actor_module.parameters() if p.grad is not None))
        got = report[f"rep_layer/step_g/{i + 1:02d}"]
        assert abs(got - want.item()) < 1e-5 * max(1.0, want.item()), (i, got, want)
    a2 = FakeActor(rep_layer_weighting="gradnorm")
    ada_begin_step(a2, {"rep_layer_weights": None, "ada_grad_probe": False})
    ada_rep_loss(a2, s4, t4, pmask, "token-mean", 3, {})
    assert not any(k.startswith("rep_layer/step_g/") for k in ada_end_step(a2)), "step_g without a probe"
    print("GradNorm probe check OK")

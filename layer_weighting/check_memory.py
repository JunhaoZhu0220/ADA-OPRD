from __future__ import annotations

import os

import numpy as np
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_rep_distillation_metrics
from verl.utils import ada_teacher_stash as stash
from verl.utils.rep_distillation import (
    _extract_single_layer_response_repr,
    _forward_full_last_layer_hidden,
    compact_response_repr_by_positions,
    get_rep_distillation_hidden_state_indices,
    hidden_states_tuple_to_response_repr,
    stack_layer_response_reprs,
    validate_rep_distillation_layers,
)


def check_layer_lists() -> None:
    assert get_rep_distillation_hidden_state_indices(29, "20-28") == list(range(20, 29))
    assert get_rep_distillation_hidden_state_indices(29, "4+8+28") == [4, 8, 28]
    assert get_rep_distillation_hidden_state_indices(29, "all") == list(range(1, 29))
    assert validate_rep_distillation_layers(28) == "28" and validate_rep_distillation_layers("last") == "last"
    for bad in ("29-30", "4,8", "first"):
        try:
            get_rep_distillation_hidden_state_indices(29, bad)
        except ValueError:
            continue
        raise AssertionError(f"rep_distillation_layers {bad!r} accepted")
    print("layer lists check OK")


def check_teacher_stash() -> None:
    reprs = torch.randn(4, 3, 5, 2)
    old_env = os.environ.get("REP_TEACHER_STASH")
    os.environ["REP_TEACHER_STASH"] = "0"
    off = DataProto.from_dict(tensors={"x": torch.zeros(4, 1)})
    stash.tag_rows(off)
    assert stash.ROW_KEY not in off.non_tensor_batch and stash.stash_teacher_repr(off, reprs) is reprs
    os.environ["REP_TEACHER_STASH"] = "1"

    def held_batch():
        b = DataProto.from_dict(tensors={"x": torch.zeros(4, 1)})
        stash.tag_rows(b)
        placeholder = stash.stash_teacher_repr(b, reprs)
        assert placeholder.shape == (4, 1) and stash.is_placeholder(placeholder), placeholder.shape
        return b.union(DataProto.from_dict(tensors={stash.REPR_KEY: placeholder}))

    same = held_batch()
    stash.restore_teacher_repr(same)
    assert same.batch[stash.REPR_KEY] is reprs and not stash._STASH, "same order: not the stashed tensor itself"
    shuffled = held_batch()
    shuffled.reorder(torch.tensor([2, 0, 3, 1]))
    stash.restore_teacher_repr(shuffled)
    assert torch.equal(shuffled.batch[stash.REPR_KEY], reprs[[2, 0, 3, 1]]), "reordered rows not matched by id"
    opd = DataProto.from_dict(tensors={"x": torch.zeros(4, 1)})
    stash.tag_rows(opd)
    stash.restore_teacher_repr(opd)
    assert stash.REPR_KEY not in opd.batch.keys(), "OPD batch changed"
    for bad in ("nothing stashed", "row missing"):
        b = held_batch()
        if bad == "nothing stashed":
            stash._STASH.clear()
        else:
            b.non_tensor_batch[stash.ROW_KEY] = np.array([0, 1, 2, 9])
        try:
            stash.restore_teacher_repr(b)
        except RuntimeError:
            continue
        raise AssertionError(f"teacher stash accepted: {bad}")
    if old_env is None:
        os.environ.pop("REP_TEACHER_STASH")
    else:
        os.environ["REP_TEACHER_STASH"] = old_env
    meta = {"rep_distillation_layers": "all", "rep_distillation_positions": "last_k", "rep_distillation_last_k": 5}
    rmask_m = torch.ones(4, 6)
    real = DataProto.from_dict(tensors={stash.REPR_KEY: torch.randn(4, 3, 5, 2), "response_mask": rmask_m},
                               meta_info=meta)
    held = DataProto.from_dict(tensors={stash.REPR_KEY: torch.zeros(4, 1), "response_mask": rmask_m}, meta_info=meta)
    assert "rep/teacher_repr_norm/mean" in compute_rep_distillation_metrics(real)
    assert compute_rep_distillation_metrics(held) == {}, "driver metrics read the placeholder"
    print("teacher stash check: off by default, placeholder, same tensor back, reordered rows, OPD batches, missing "
          "rows, driver metrics OK")


def check_student_forward() -> None:
    torch.manual_seed(0)
    tiny = Qwen2ForCausalLM(Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                                        num_attention_heads=4, num_key_value_heads=2)).eval()
    calls = []
    hook = tiny.register_forward_pre_hook(lambda m, args, kwargs: calls.append(kwargs.get("logits_to_keep")),
                                          with_kwargs=True)
    ids = torch.randint(0, 97, (2, 7))
    att = torch.ones_like(ids)
    pos = torch.arange(7).expand(2, 7)
    with torch.no_grad():
        got = _forward_full_last_layer_hidden(tiny, ids, att, pos, use_remove_padding=False, layers="all")
        want = tiny(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False,
                    output_hidden_states=True).hidden_states
    hook.remove()
    assert calls == [1, None], calls
    assert len(got) == len(want) and all(torch.equal(a, b) for a, b in zip(got, want)), "hidden states changed"
    print("student forward check: logits for the last position only, hidden states identical OK")


def check_compaction() -> None:
    torch.manual_seed(2)
    rmask = torch.tensor([[1] * 12, [1] * 7 + [0] * 5, [1] * 3 + [0] * 9], dtype=torch.float32)
    for positions in ("last_k", "first_k"):
        hs = tuple(torch.randn(3, 16, 5, requires_grad=True) for _ in range(4))
        new = hidden_states_tuple_to_response_repr(hs, rmask, positions, "all", last_k=4, first_k=4)
        old_stack = stack_layer_response_reprs([_extract_single_layer_response_repr(h.float(), rmask, positions)
                                                for h in hs[1:]])
        old, _ = compact_response_repr_by_positions(old_stack, rmask, positions, 4, 4)
        assert new.shape == old.shape and torch.equal(new, old), (positions, new.shape, old.shape)
        w = torch.randn_like(new)
        g_new = torch.autograd.grad((new * w).sum(), hs[1:], retain_graph=True)
        g_old = torch.autograd.grad((old * w).sum(), hs[1:])
        assert all(torch.equal(a, b) for a, b in zip(g_new, g_old)), f"{positions}: gradients differ"
    one = hidden_states_tuple_to_response_repr(hs, rmask, positions, "3-3", last_k=4, first_k=4)
    assert one.shape == (3, 1, 4, 5) and torch.equal(one[:, 0], new[:, 2]), one.shape
    print("per-layer compaction check: values and gradients identical, one-block lists 4-D OK")

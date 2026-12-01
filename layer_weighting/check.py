from __future__ import annotations

import os
from types import SimpleNamespace

import check_memory
import check_weights
import numpy as np
import torch
import verl
from verl.utils import hf_tokenizer
from verl.utils.ada_rollout_log import ada_rollout_log
from verl.utils.rep_distillation import normalized_cosine_similarity, normalized_mse_loss


def check_plain_mse() -> None:
    h = torch.randn(2, 5, 8)
    mse, cos = normalized_mse_loss(h, 2 * h).item(), normalized_cosine_similarity(h, 2 * h).item()
    print(f"verl loaded from {verl.__file__}; mse(h, 2h)={mse:.4f} cos(h, 2h)={cos:.4f}")
    assert "/oprd_src/" in verl.__file__, "patched copy not on the path"
    assert mse > 0.1 and abs(cos - 1) < 1e-5, "rep loss still normalized, or the cosine metric changed"


def check_rollout_log() -> None:
    tok = hf_tokenizer(os.environ["TOKENIZER_DIR"])
    texts = ["So the answer is \\boxed{34}.", "I think it is \\boxed{7}.", "no final answer", "So:\nAnswer: 34"]
    ids = [tok(t, add_special_tokens=False).input_ids for t in texts]
    width = max(map(len, ids))
    responses = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x in ids])
    mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x in ids])
    prompts = torch.tensor([tok("What is 3 + 31?", add_special_tokens=False).input_ids] * len(texts))
    batch = SimpleNamespace(
        batch={"prompts": prompts, "responses": responses, "attention_mask": torch.cat([torch.ones_like(prompts), mask], 1)},
        non_tensor_batch={"reward_model": np.array([{"ground_truth": "34"}] * len(texts), dtype=object)},
    )
    metrics = ada_rollout_log(tok, batch, step=1)
    print("rollout logging check:", metrics)
    assert abs(metrics["rollout/acc"] - 2 / 4) < 1e-6 and abs(metrics["rollout/has_boxed"] - 2 / 4) < 1e-6
    assert abs(metrics["rollout/has_answer_line"] - 1 / 4) < 1e-6


def check_privileged_teacher() -> None:
    from verl import DataProto
    from verl.utils import ada_privileged_teacher as pt

    tok = hf_tokenizer(os.environ["TOKENIZER_DIR"])
    questions = ["What is 3 + 31?", "Find the sum of all integer bases b > 9 for which 17_b divides 97_b."]
    chats = [[{"role": "user", "content": q}] for q in questions]
    rows = [pt.prompt_ids(tok, c) for c in chats]
    replies = [tok("So the answer is 34.", add_special_tokens=False).input_ids, tok("70", add_special_tokens=False).input_ids]
    width, longest, pad = max(map(len, replies)), max(map(len, rows)), tok.pad_token_id
    prompts = torch.tensor([[pad] * (longest - len(r)) + r for r in rows])
    responses = torch.tensor([r + [pad] * (width - len(r)) for r in replies])
    prompt_mask = torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows])
    response_mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in replies])
    raw = np.empty(len(chats), dtype=object)
    for i, chat in enumerate(chats):
        raw[i] = chat
    data = DataProto.from_dict(
        tensors={"prompts": prompts, "responses": responses, "attention_mask": torch.cat([prompt_mask, response_mask], 1)},
        non_tensors={"raw_prompt": raw,
                     "reward_model": np.array([{"ground_truth": "34"}, {"ground_truth": "70"}], dtype=object)})
    model = SimpleNamespace(path=os.environ["TOKENIZER_DIR"], get=lambda key, default=None: default)
    worker = SimpleNamespace(config=SimpleNamespace(model=model))
    assert pt.worker_tokenizer(worker).encode("34") == tok.encode("34")
    assert pt.worker_tokenizer(SimpleNamespace(tokenizer=tok)) is tok
    old = os.environ.pop(pt.HINT_ENV, None)
    try:
        assert pt.privileged_inputs(worker, data) is None
        os.environ[pt.HINT_ENV] = "answer"
        out = pt.privileged_inputs(worker, data)
        ids, mask = out.batch["input_ids"], out.batch["attention_mask"]
        assert torch.equal(ids[:, -width:], responses) and torch.equal(mask[:, -width:], response_mask)
        assert torch.equal(out.batch["responses"], responses)
        for i, (chat, answer) in enumerate(zip(chats, ("34", "70"))):
            teacher_prompt = ids[i, :-width][mask[i, :-width].bool()].tolist()
            assert teacher_prompt == pt.prompt_ids(tok, pt.with_hint(chat, answer))
            assert f"Here is a reference answer: {answer}" in tok.decode(teacher_prompt)
            assert tok.decode(teacher_prompt).startswith(tok.decode(rows[i]).split(questions[i])[0])
        positions = out.batch["position_ids"]
        assert positions[0, -width] == mask[0, :-width].sum() and positions[1, -width] == mask[1, :-width].sum()
        other = np.empty(2, dtype=object)
        for i in range(2):
            other[i] = [{"role": "user", "content": "another question"}]
        bad = DataProto.from_dict(tensors=dict(data.batch), non_tensors={
            "raw_prompt": other, "reward_model": data.non_tensor_batch["reward_model"]})
        try:
            pt.privileged_inputs(worker, bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError("a prompt that differs from the student's was accepted")
        os.environ[pt.HINT_ENV] = "solution"
        try:
            pt.privileged_inputs(worker, data)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{pt.HINT_ENV}=solution accepted")
    finally:
        os.environ.pop(pt.HINT_ENV, None)
        if old is not None:
            os.environ[pt.HINT_ENV] = old
    print("privileged teacher check: off by default, answer in the teacher prompt, responses aligned, positions, "
          "prompt mismatch rejected OK")


def main() -> None:
    check_plain_mse()
    check_weights.check_layer_loss()
    check_weights.check_dynamic_state()
    check_weights.check_actor_weights()
    check_weights.check_grad_probe()
    check_memory.check_layer_lists()
    check_memory.check_teacher_stash()
    check_memory.check_student_forward()
    check_memory.check_compaction()
    check_rollout_log()
    check_privileged_teacher()
    print("all checks passed")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os

import torch

HINT_ENV = "ADA_TEACHER_HINT"
CHAT_KWARGS = {"enable_thinking": False}
HINT = ("\n\nHere is a reference answer: {answer}\n\n"
        "After understanding the reference answer, please try to solve this problem using your own approach below:")
_shown = False
_tokenizers: dict = {}


def enabled() -> bool:
    mode = os.environ.get(HINT_ENV, "")
    if mode not in ("", "answer"):
        raise ValueError(f"{HINT_ENV} must be unset or 'answer', got {mode!r}")
    return mode == "answer"


def with_hint(messages, answer: str) -> list[dict]:
    messages = [dict(m) for m in messages]
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not users:
        raise ValueError("privileged teacher: the prompt has no user message")
    messages[users[-1]]["content"] = messages[users[-1]]["content"] + HINT.format(answer=answer)
    return messages


def prompt_ids(tokenizer, messages) -> list[int]:
    text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **CHAT_KWARGS)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def student_prompt_ids(data, row: int) -> list[int]:
    prompts = data.batch["prompts"]
    mask = data.batch["attention_mask"][row, : prompts.shape[-1]].bool()
    return prompts[row][mask].tolist()


def worker_tokenizer(worker):
    tokenizer = getattr(worker, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer
    path = worker.config.model.path
    if path not in _tokenizers:
        from verl.utils import hf_tokenizer
        from verl.utils.fs import copy_to_local

        local = copy_to_local(path, use_shm=worker.config.model.get("use_shm", False))
        _tokenizers[path] = hf_tokenizer(local, trust_remote_code=worker.config.model.get("trust_remote_code", False))
    return _tokenizers[path]


def privileged_inputs(worker, data):
    global _shown
    if not enabled():
        return None
    tokenizer = worker_tokenizer(worker)
    from verl import DataProto
    from verl.utils.model import compute_position_id_with_mask

    responses = data.batch["responses"]
    width = responses.shape[-1]
    response_mask = data.batch["attention_mask"][:, -width:]
    rows = []
    for i in range(responses.shape[0]):
        messages = list(data.non_tensor_batch["raw_prompt"][i])
        if prompt_ids(tokenizer, messages) != student_prompt_ids(data, i):
            raise RuntimeError(f"privileged teacher: row {i}: the rebuilt prompt differs from the student's prompt")
        answer = str(data.non_tensor_batch["reward_model"][i]["ground_truth"])
        rows.append(prompt_ids(tokenizer, with_hint(messages, answer)))
    longest = max(len(r) for r in rows)
    pad = tokenizer.pad_token_id
    prompt = torch.tensor([[pad] * (longest - len(r)) + r for r in rows], dtype=responses.dtype)
    prompt_mask = torch.tensor([[0] * (longest - len(r)) + [1] * len(r) for r in rows], dtype=response_mask.dtype)
    prompt, prompt_mask = prompt.to(responses.device), prompt_mask.to(responses.device)
    attention_mask = torch.cat([prompt_mask, response_mask], dim=1)
    if not _shown:
        _shown = True
        print(f"privileged teacher prompt, row 0: {tokenizer.decode(rows[0])!r}", flush=True)
    return DataProto.from_dict({
        "input_ids": torch.cat([prompt, responses], dim=1),
        "attention_mask": attention_mask,
        "position_ids": compute_position_id_with_mask(attention_mask),
        "responses": responses,
    })

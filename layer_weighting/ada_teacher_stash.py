from __future__ import annotations

import os

import numpy as np
import torch

ROW_KEY = "ada_row"
REPR_KEY = "teacher_last_hidden_repr"
_STASH: dict = {}


def enabled() -> bool:
    return os.environ.get("REP_TEACHER_STASH", "0") == "1"


def tag_rows(batch) -> None:
    if enabled():
        batch.non_tensor_batch[ROW_KEY] = np.arange(len(batch))


def stash_teacher_repr(data, repr_tensor: torch.Tensor) -> torch.Tensor:
    if not enabled() or ROW_KEY not in data.non_tensor_batch:
        return repr_tensor
    rows = np.asarray(data.non_tensor_batch[ROW_KEY])
    if len(rows) != repr_tensor.size(0):
        raise RuntimeError(f"teacher stash: {len(rows)} row ids for {repr_tensor.size(0)} representations")
    _STASH.clear()
    _STASH.update(rows=rows.copy(), repr=repr_tensor)
    return torch.zeros(repr_tensor.size(0), 1, dtype=repr_tensor.dtype, device=repr_tensor.device)


def is_placeholder(repr_tensor: torch.Tensor) -> bool:
    return repr_tensor.dim() == 2 and repr_tensor.size(-1) == 1


def restore_teacher_repr(data) -> None:
    if not enabled() or ROW_KEY not in data.non_tensor_batch:
        return
    if REPR_KEY not in data.batch.keys() or not is_placeholder(data.batch[REPR_KEY]):
        return
    if "repr" not in _STASH:
        raise RuntimeError("teacher stash: the actor update found no stashed teacher representations (the teacher "
                           "and the actor must run in the same worker process)")
    rows = np.asarray(data.non_tensor_batch[ROW_KEY])
    stashed_rows, repr_tensor = _STASH.pop("rows"), _STASH.pop("repr")
    if np.array_equal(rows, stashed_rows):
        data.batch[REPR_KEY] = repr_tensor
        return
    position = {int(r): i for i, r in enumerate(stashed_rows)}
    missing = [int(r) for r in rows if int(r) not in position]
    if missing:
        raise RuntimeError(f"teacher stash: rows {missing[:8]} of the actor update were not computed by this worker")
    index = torch.as_tensor([position[int(r)] for r in rows], dtype=torch.long, device=repr_tensor.device)
    data.batch[REPR_KEY] = repr_tensor.index_select(0, index)

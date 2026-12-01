from __future__ import annotations

import torch


class FakeActor:
    def __init__(self, **cfg):
        self.config = cfg


def batch():
    torch.manual_seed(0)
    s4, t4 = torch.randn(2, 3, 5, 4), 3 * torch.randn(2, 3, 5, 4)
    pmask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.float32)
    return s4, t4, pmask, distances(s4, t4, pmask)


def distances(s4, t4, pmask):
    return torch.stack([(((s4[:, i] - t4[:, i]) ** 2).mean(-1) * pmask).sum() / pmask.sum() for i in range(3)])

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn


class NaiveDDP(nn.Module):
    """Container that keeps the parameters of `module` in sync across ranks."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module  # the tests read `.module`
        self._broadcast_parameters()

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @torch.no_grad()
    def _broadcast_parameters(self) -> None:
        """Overwrite every rank's parameters with rank 0's, in place."""
        for param in self.parameters():
            dist.broadcast(param, src=0)

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        """Replace each parameter's gradient with its average over all ranks, in place.

        Call after loss.backward() and before optimizer.step().
        """
        for param in self.parameters():
            if param.grad is None:
                continue

            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

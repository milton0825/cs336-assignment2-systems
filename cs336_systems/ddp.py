from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class NaiveDDP(nn.Module):
    """Container that keeps the parameters of `module` in sync across ranks."""

    def __init__(self, module: nn.Module, flat_gradient: bool = False):
        super().__init__()
        self.module = module  # the tests read `.module`
        self._broadcast_parameters()
        self.flat_gradient = flat_gradient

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
        grads = [p.grad for p in self.parameters() if p.grad is not None]
        if self.flat_gradient:
            flatten_grads = _flatten_dense_tensors(grads)
            dist.all_reduce(flatten_grads, op=dist.ReduceOp.AVG)

            for grad, avg in zip(grads, _unflatten_dense_tensors(flatten_grads, grads)):
                grad.copy_(avg)

            return

        for grad in grads:
            dist.all_reduce(grad, op=dist.ReduceOp.AVG)

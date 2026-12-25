from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """Optimizer whose state is split across ranks.

    Problem (optimizer_state_sharding). Every rank holds all the parameters, but its wrapped
    optimizer only updates (and only keeps state for) the ones that rank owns. Parameter i of
    each group belongs to rank i % world_size.
    """

    def __init__(self, params, optimizer_cls: type[Optimizer], **kwargs: Any):
        """
        Args:
            params: parameters, or parameter groups (dicts), to optimize; same order on every rank.
            optimizer_cls: optimizer to wrap, e.g. torch.optim.AdamW.
            **kwargs: forwarded to optimizer_cls, e.g. lr.
        """
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # super().__init__ calls self.add_param_group, which checks this.
        self.optimizer: Optimizer | None = None
        super().__init__(params, kwargs)

        my_param_groups = [self._get_my_param_group(group) for group in self.param_groups]
        self.optimizer = optimizer_cls(my_param_groups, **kwargs)

    def _get_my_param_group(self, param_group: dict[str, Any]) -> dict[str, Any]:
        """Copy of param_group with only the parameters this rank owns (possibly none)."""
        my_param_group = param_group.copy()
        my_param_group["params"] = [param for i, param in enumerate(param_group["params"]) if i % self.world_size == self.rank]
        return my_param_group

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Register a group and give this rank's share of it to the wrapped optimizer.

        Called by super().__init__, and possibly again later during training.
        """
        super().add_param_group(param_group)

        # None during construction: __init__ then hands over all the groups at once.
        if self.optimizer is not None:
            self.optimizer.add_param_group(self._get_my_param_group(param_group))

    def step(self, closure: Callable[[], float] | None = None, **kwargs: Any) -> float | None:
        """Update this rank's parameters, then sync all parameters across ranks.

        Returns:
            What the wrapped optimizer's step() returns (the closure's loss, or None).
        """

        # Sync hyperparameter update from scheduler to optimizer
        for group, my_group in zip(self.param_groups, self.optimizer.param_groups):
            my_group.update({k: v for k, v in group.items() if k != "params"})

        loss = self.optimizer.step(closure, **kwargs)
        with torch.no_grad():
            for group in self.param_groups:
                for i, param in enumerate(group["params"]):
                    dist.broadcast(param, src=i % self.world_size)
        return loss

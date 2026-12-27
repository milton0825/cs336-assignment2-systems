from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.distributed as dist
from cs336_basics.model import Embedding, Linear
from torch import Tensor, nn


# Reduce-scatters that may run at once. Each one keeps a full gradient in memory until it is done.
MAX_PENDING_GRADIENTS = 2


@dataclass(eq=False)
class ShardedWeight:
    """The weight of one Linear or Embedding layer, split across ranks along dim 0."""

    index: int  # position in FSDP.sharded_weights
    param: nn.Parameter  # the layer's `weight`; param.data is `shard`, except while the layer needs `full`
    shard: Tensor  # this rank's rows: the FP32 master weight, which the optimizer updates
    full: Tensor  # buffer for all the rows, in the compute dtype; its storage is empty while not in use
    gather_handle: dist.Work | None = None  # all-gather into `full` that nobody has waited for yet


@dataclass(eq=False)
class PendingGradient:
    """A reduce-scatter that was started in this backward pass."""

    weight: ShardedWeight
    full_grad: Tensor  # input; keep a reference to it until the reduce-scatter is done
    shard_grad: Tensor  # output: this rank's rows of the averaged gradient, in the compute dtype
    handle: dist.Work


class FSDP(nn.Module):
    """Fully-sharded data parallel: each rank stores only its slice of every Linear and Embedding weight.

    Problem (fsdp). Full weights exist only while a layer needs them. All other parameters (the
    norms) are replicated, as in DDP. Call finish_gradient_synchronization() after
    loss.backward() and before optimizer.step().

    Life of one sharded weight in a training step:
        forward:   start all-gather (2 layers ahead) -> wait, use full -> free full
        backward:  all-gather again -> use full -> reduce-scatter the gradient, free full
        finish:    wait for the reduce-scatter -> param.grad = this rank's rows, in FP32
    """

    def __init__(self, module: nn.Module, compute_dtype: torch.dtype | None = None):
        """
        Args:
            module: model to wrap. Its weights are sharded in place.
            compute_dtype: dtype to communicate and compute the sharded weights in (default: keep
                their own). Master weights and gradients given to the optimizer stay in FP32.
        """
        super().__init__()
        self.module = module  # the tests read `.module`
        self.compute_dtype = compute_dtype
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.sharded_weights: list[ShardedWeight] = []  # in module.modules() order
        self.replicated_params: list[nn.Parameter] = []
        self._pending_gradients: deque[PendingGradient] = deque()  # oldest first

        self._broadcast_parameters()
        self._shard_weights()

    def forward(self, *inputs, **kwargs):
        # Later layers are gathered by the layer two before them; the first two have none.
        for weight in self.sharded_weights[:2]:
            self._start_gather(weight)

        return self.module(*inputs, **kwargs)

    # ---- Setup ----

    @torch.no_grad()
    def _broadcast_parameters(self) -> None:
        """Overwrite every rank's parameters with rank 0's, in place, while they are still full."""
        for param in self.module.parameters():
            dist.broadcast(param, src=0)

    def _shard_weights(self) -> None:
        """Fill sharded_weights and replicated_params, and register the hooks of each sharded layer.

        A weight whose rows can't be split evenly over the ranks is replicated instead.
        """
        for module in self.module.modules():
            if isinstance(module, (Linear, Embedding)) and module.weight.shape[0] % self.world_size == 0:
                self._shard_weight(module)
            else:
                # recurse=False: submodules get their own turn in this loop.
                self.replicated_params.extend(module.parameters(recurse=False))

    def _shard_weight(self, layer: Linear | Embedding) -> None:
        """Keep only this rank's rows of the layer's weight, and register its hooks."""
        param = layer.weight
        shard_size = param.shape[0] // self.world_size
        start = self.rank * shard_size

        full = torch.empty(param.shape, dtype=self.compute_dtype or param.dtype, device=param.device)
        full.untyped_storage().resize_(0)

        weight = ShardedWeight(
            index=len(self.sharded_weights),
            param=param,
            shard=param.data[start : start + shard_size].clone(),  # a view would keep all the rows in memory
            full=full,
        )
        param.data = weight.shard
        self.sharded_weights.append(weight)
        self._register_hooks(layer, weight)

    def _register_hooks(self, layer: Linear | Embedding, weight: ShardedWeight) -> None:
        """Make the layer call the four hooks below at the right moments."""
        layer.register_forward_pre_hook(lambda module, args: self._before_forward(weight))
        layer.register_forward_hook(lambda module, args, output: self._after_forward(weight))
        # Only Linear reads its weight in the backward pass, to compute the gradient of its input.
        if isinstance(layer, Linear):
            layer.register_full_backward_pre_hook(lambda module, grad_output: self._before_backward(weight))
        weight.param.register_post_accumulate_grad_hook(lambda param: self._after_gradient(weight))

    # ---- Moving one weight between its shard and the full tensor ----

    @torch.no_grad()
    def _start_gather(self, weight: ShardedWeight) -> None:
        """Start the all-gather of `shard` into `full`, without waiting. No-op if already started."""
        if weight.gather_handle is not None:
            return

        full = weight.full
        full.untyped_storage().resize_(full.numel() * full.element_size())
        # Cast before sending, so that a smaller compute dtype also saves bandwidth.
        weight.gather_handle = dist.all_gather_into_tensor(full, weight.shard.to(full.dtype), async_op=True)

    def _use_full(self, weight: ShardedWeight) -> None:
        """Make param.data the full weight, waiting for its all-gather (and starting it if needed)."""
        self._start_gather(weight)
        weight.gather_handle.wait()
        weight.gather_handle = None
        weight.param.data = weight.full

    def _free_full(self, weight: ShardedWeight) -> None:
        """Make param.data the shard again and release the memory of `full`.

        Autograd saves the full weight in the forward pass, so dropping our reference would not
        free it. Emptying the storage does, and the next all-gather refills that same storage, so
        the saved tensor is valid again in the backward pass.
        """
        weight.param.data = weight.shard
        weight.full.untyped_storage().resize_(0)

    # ---- Hooks ----

    def _before_forward(self, weight: ShardedWeight) -> None:
        self._use_full(weight)

    def _after_forward(self, weight: ShardedWeight) -> None:
        """Free this weight and start gathering the one two layers later."""
        self._free_full(weight)

        next_index = weight.index + 2
        if next_index < len(self.sharded_weights):
            self._start_gather(self.sharded_weights[next_index])

    def _before_backward(self, weight: ShardedWeight) -> None:
        self._use_full(weight)

    @torch.no_grad()
    def _after_gradient(self, weight: ShardedWeight) -> None:
        """Start averaging the full gradient over all ranks, keeping only this rank's rows.

        Finishes the oldest reduce-scatter first if too many are pending, to free its full gradient.
        """
        full_grad = weight.param.grad
        weight.param.grad = None
        self._free_full(weight)

        while len(self._pending_gradients) >= MAX_PENDING_GRADIENTS:
            self._finish_oldest_gradient()

        shard_grad = torch.empty(weight.shard.shape, dtype=full_grad.dtype, device=full_grad.device)
        handle = dist.reduce_scatter_tensor(shard_grad, full_grad, op=dist.ReduceOp.AVG, async_op=True)
        self._pending_gradients.append(PendingGradient(weight, full_grad, shard_grad, handle))

    def _finish_oldest_gradient(self) -> None:
        """Wait for the oldest reduce-scatter and set its param.grad, dropping the full gradient."""
        pending = self._pending_gradients.popleft()
        pending.handle.wait()
        param = pending.weight.param
        param.grad = pending.shard_grad.to(param.dtype)

    # ---- After the backward pass ----

    @torch.no_grad()
    def finish_gradient_synchronization(self) -> None:
        """Wait for all gradient communication, so that every param.grad is ready for the optimizer."""
        while self._pending_gradients:
            self._finish_oldest_gradient()

        for param in self.replicated_params:
            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

    @torch.no_grad()
    def gather_full_params(self) -> dict[str, Tensor]:
        """Return every parameter of the wrapped module by name, with sharded ones gathered in FP32.

        Every rank has to call this.
        """
        full_params = {}
        for name, param in self.module.named_parameters():
            if any(param is weight.param for weight in self.sharded_weights):
                full = torch.empty(param.shape[0] * self.world_size, *param.shape[1:], dtype=param.dtype, device=param.device)
                dist.all_gather_into_tensor(full, param.data)
                full_params[name] = full
            else:
                full_params[name] = param.data
        return full_params

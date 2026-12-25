"""Measure memory and step time with and without optimizer state sharding, on a single node.

Problem (optimizer_state_sharding_accounting) (a) and (b). Run once without and once with
--sharded; everything else, including the DDP version (naive), is the same in both runs. Each
rank is its own process with its own GPU and its own batch: --batch-size is per GPU. The backend
is NCCL on CUDA and Gloo on CPU (debugging only; there are no GPU memory numbers on CPU).

Rank 0 writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}. The default run name is
<group>-<size>-<backend>-gpus=<world_size>-ctx=<context_length>-batch=<batch_size>[-sharded].
If any rank runs out of GPU memory, summary.json has status "oom" and the exit code is 1.

Examples:
    uv run --frozen python -m scripts.benchmark_sharded_optimizer --size tiny --device cpu --context-length 32 --runs-dir /tmp/runs
    uv run --frozen python -m scripts.benchmark_sharded_optimizer --size large
    uv run --frozen python -m scripts.benchmark_sharded_optimizer --size large --sharded
"""

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor

from cs336_basics.nn_utils import cross_entropy
from cs336_basics.optimizer import AdamW
from cs336_systems.ddp import NaiveDDP
from cs336_systems.sharded_optimizer import ShardedOptimizer
from cs336_systems.tracking import RunLogger
from scripts.benchmark import BenchmarkConfig, build_model, device_info, random_batch, synchronize
from scripts.benchmark_all_reduce import BACKENDS, cleanup, setup
from scripts.benchmark_ddp import SIZES


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of one run. Passed to every worker process, so it must stay picklable."""

    size: str  # key of SIZES
    world_size: int  # number of processes, one GPU each
    batch_size: int  # per GPU
    context_length: int
    warmup_steps: int
    measure_steps: int
    device: str  # key of BACKENDS
    seed: int
    sharded: bool  # use ShardedOptimizer instead of plain AdamW
    runs_dir: str
    group: str
    run_name: str

    @property
    def backend(self) -> str:
        return BACKENDS[self.device]

    @property
    def run_dir(self) -> pathlib.Path:
        return pathlib.Path(self.runs_dir) / self.run_name

    def model_config(self, device: str) -> BenchmarkConfig:
        """The config that scripts.benchmark's build_model and random_batch take."""
        return BenchmarkConfig(**SIZES[self.size], size=self.size, context_length=self.context_length, batch_size=self.batch_size, device=device)


@dataclasses.dataclass(frozen=True)
class MemoryStats:
    """One rank's GPU memory at one point in training. None on CPU."""

    allocated_bytes: int | None  # held by tensors right now
    peak_bytes: int | None  # highest value of the above since the last reset


@dataclasses.dataclass(frozen=True)
class MemoryReport:
    """One rank's memory at the three points part (a) asks for, and what its tensors add up to."""

    after_init: MemoryStats
    before_step: MemoryStats
    after_step: MemoryStats
    param_bytes: int
    grad_bytes: int
    optimizer_state_bytes: int


def is_cuda(device: str) -> bool:
    return torch.device(device).type == "cuda"


def build_optimizer(config: Config, model_config: BenchmarkConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """AdamW over the model's parameters, sharded across ranks if config.sharded."""
    hyperparameters = dict(
        lr=model_config.lr,
        betas=(model_config.beta1, model_config.beta2),
        eps=model_config.eps,
        weight_decay=model_config.weight_decay,
    )
    if config.sharded:
        return ShardedOptimizer(model.parameters(), AdamW, **hyperparameters)
    return AdamW(model.parameters(), **hyperparameters)


def memory_stats(device: str) -> MemoryStats:
    """Read this rank's current and peak GPU memory."""
    if not is_cuda(device):
        return MemoryStats(allocated_bytes=None, peak_bytes=None)
    return MemoryStats(allocated_bytes=torch.cuda.memory_allocated(device), peak_bytes=torch.cuda.max_memory_allocated(device))


def reset_peak_memory(device: str) -> None:
    """Make the next peak reading cover only what happens from now on (no-op on CPU)."""
    if is_cuda(device):
        torch.cuda.reset_peak_memory_stats(device)


def tensor_bytes(model: torch.nn.Module, optimizer: torch.optim.Optimizer) -> tuple[int, int, int]:
    """Bytes this rank holds in (parameters, gradients, optimizer state)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    grad_bytes = sum(p.grad.numel() * p.grad.element_size() for p in model.parameters() if p.grad is not None)

    # ShardedOptimizer keeps no state itself; the optimizer it wraps does.
    stateful = optimizer.optimizer if isinstance(optimizer, ShardedOptimizer) else optimizer
    state_tensors = [v for param_state in stateful.state.values() for v in param_state.values() if isinstance(v, Tensor)]
    state_bytes = sum(t.numel() * t.element_size() for t in state_tensors)
    return param_bytes, grad_bytes, state_bytes


def measure_memory(model: NaiveDDP, optimizer: torch.optim.Optimizer, x: Tensor, y: Tensor, device: str, after_init: MemoryStats) -> MemoryReport:
    """Run one training step, reading the memory directly before and after optimizer.step().

    The peak before the step covers forward, backward and gradient sync; the peak after it covers
    only the optimizer step.
    """
    model.zero_grad()

    reset_peak_memory(device)
    out = model(x)
    loss = cross_entropy(out, y)
    loss.backward()
    model.finish_gradient_synchronization()
    before_step = memory_stats(device)

    reset_peak_memory(device)
    optimizer.step()
    after_step = memory_stats(device)

    param_bytes, grad_bytes, optimizer_state_bytes = tensor_bytes(model, optimizer)
    return MemoryReport(
        after_init=after_init,
        before_step=before_step,
        after_step=after_step,
        param_bytes=param_bytes,
        grad_bytes=grad_bytes,
        optimizer_state_bytes=optimizer_state_bytes,
    )


def timed_step(model: NaiveDDP, optimizer: torch.optim.Optimizer, x: Tensor, y: Tensor, device: str) -> float:
    """Run one training step and return how long it took, in ms."""
    model.zero_grad()

    # Start all ranks together, with no earlier work left on the GPU.
    dist.barrier()
    synchronize(device)
    start_time = timeit.default_timer()

    loss = cross_entropy(model(x), y)
    loss.backward()
    model.finish_gradient_synchronization()
    optimizer.step()

    synchronize(device)
    return (timeit.default_timer() - start_time) * 1000


def summarize(times_per_rank: list[list[float]]) -> dict[str, float]:
    """Combine the step times, indexed [rank][step], into step_mean_ms and step_std_ms.

    Each step counts its slowest rank.
    """
    step_ms = [max(ranks) for ranks in zip(*times_per_rank, strict=True)]
    return {
        "step_mean_ms": statistics.mean(step_ms),
        "step_std_ms": statistics.stdev(step_ms) if len(step_ms) > 1 else 0.0,
    }


def worker(rank: int, config: Config) -> None:
    """Entry point of each process; mp.spawn passes rank as the first argument."""
    device = setup(rank, config.world_size, config.device)
    model_config = config.model_config(device)

    torch.manual_seed(config.seed + rank)  # a different batch on each rank
    model = NaiveDDP(build_model(model_config))

    after_init = memory_stats(device)

    optimizer = build_optimizer(config, model_config, model)
    x, y = random_batch(model_config)

    for _ in range(config.warmup_steps):
        timed_step(model, optimizer, x, y, device)

    # After the warm-up, because AdamW creates its state in its first step.
    memory = measure_memory(model, optimizer, x, y, device, after_init)

    times = [timed_step(model, optimizer, x, y, device) for _ in range(config.measure_steps)]

    # One entry per rank: with sharding, the ranks don't hold the same amount.
    results: list = [None] * config.world_size
    dist.all_gather_object(results, (times, memory))
    if rank == 0:
        num_params = sum(p.numel() for p in model.parameters())
        write_results(config, device, [r[0] for r in results], [r[1] for r in results], num_params)

    cleanup()


def write_results(config: Config, device: str, times_per_rank: list[list[float]], memory_per_rank: list[MemoryReport], num_params: int) -> None:
    """Write the run directory. Call on rank 0 only."""
    settings = {**dataclasses.asdict(config), **SIZES[config.size], "backend": config.backend}
    hardware = device_info(device)
    result = {"status": "ok", **summarize(times_per_rank), "memory_per_rank": [dataclasses.asdict(m) for m in memory_per_rank]}
    logger = RunLogger(config.run_dir, {**settings, **hardware})
    for step, times in enumerate(zip(*times_per_rank, strict=True)):
        logger.log({"step": step, "step_ms": list(times)})  # one list entry per rank
    logger.finish({**settings, **hardware, **result, "num_params": num_params})
    print(result, flush=True)
    print(f"wrote {logger.run_dir}")


def write_oom(config: Config) -> None:
    """Record a run in which a rank ran out of GPU memory. Called by the parent process."""
    settings = {**dataclasses.asdict(config), **SIZES[config.size], "backend": config.backend}
    hardware = device_info(config.device)
    RunLogger(config.run_dir, {**settings, **hardware}).finish({**settings, **hardware, "status": "oom"})
    print(f"OOM: {config.run_name}")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=list(SIZES), required=True, help="model size from Table 1, or tiny for debugging")
    parser.add_argument("--world-size", type=int, default=2, help="number of processes (one GPU each)")
    parser.add_argument("--batch-size", type=int, default=4, help="examples per GPU")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument("--device", choices=list(BACKENDS), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sharded", action="store_true", help="split the AdamW state across the ranks")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--group", default="sharded_optimizer")
    parser.add_argument("--run-name", default=None, help="default: <group>-<size>-<backend>-gpus=<world_size>-ctx=<context_length>-batch=<batch_size>[-sharded]")
    args = parser.parse_args()

    # Checked here so that a bad config fails before any process is spawned.
    if args.device == "cuda" and torch.cuda.device_count() < args.world_size:
        parser.error(f"--world-size {args.world_size} needs {args.world_size} GPUs, found {torch.cuda.device_count()}")
    suffix = "-sharded" if args.sharded else ""
    args.run_name = args.run_name or f"{args.group}-{args.size}-{BACKENDS[args.device]}-gpus={args.world_size}-ctx={args.context_length}-batch={args.batch_size}{suffix}"
    config = Config(**vars(args))
    if config.run_dir.exists():
        parser.error(f"{config.run_dir} already exists; pick another --run-name")
    return config


def main() -> None:
    config = parse_args()
    try:
        mp.spawn(fn=worker, args=(config,), nprocs=config.world_size, join=True)
    except mp.ProcessRaisedException as error:
        if "OutOfMemoryError" not in str(error):
            raise
        write_oom(config)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

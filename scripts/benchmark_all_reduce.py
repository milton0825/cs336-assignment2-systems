"""Benchmark all-reduce on a single node with multiple processes.

Problem (distributed_communication_single_node). Runs one configuration per launch: one
--world-size and one --size-mb (float32 data, 1 MB = 10^6 bytes). Each rank is its own
process with its own GPU. The backend is NCCL on CUDA and Gloo on CPU (local debugging only).

Rank 0 writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}. The default run
name is <group>-<backend>-gpus=<world_size>-size=<size_mb>MB.

Examples:
    uv run python -m scripts.benchmark_all_reduce --world-size 2 --size-mb 1 --device cpu --runs-dir /tmp/runs
    uv run python -m scripts.benchmark_all_reduce --world-size 4 --size-mb 1000

Sweep (each config in its own launch):
    for n in 2 4 6; do for mb in 1 10 100 1000; do
        uv run python -m scripts.benchmark_all_reduce --world-size $n --size-mb $mb
    done; done
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import statistics
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_systems.tracking import RunLogger
from scripts.benchmark import device_info

BACKENDS = {"cuda": "nccl", "cpu": "gloo"}


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of one run. Passed to every worker process, so it must stay picklable."""

    world_size: int  # number of processes, one GPU each
    size_mb: int  # tensor size, 1 MB = 10^6 bytes
    warmup_steps: int
    measure_steps: int
    device: str  # key of BACKENDS
    runs_dir: str
    group: str
    run_name: str

    @property
    def backend(self) -> str:
        return BACKENDS[self.device]

    @property
    def size_bytes(self) -> int:
        return self.size_mb * 10**6

    @property
    def run_dir(self) -> pathlib.Path:
        return pathlib.Path(self.runs_dir) / self.run_name


def setup(rank: int, world_size: int, device_type: str) -> str:
    """Join the process group and return this rank's device string."""
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"

    device = "cpu"
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        device = f"cuda:{rank}"

    dist.init_process_group(backend=BACKENDS[device_type], rank=rank, world_size=world_size)
    return device


def cleanup() -> None:
    """Leave the process group."""
    dist.destroy_process_group()


def synchronize(device: str) -> None:
    """Block until all queued work on `device` has finished (no-op on CPU)."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def time_all_reduce(data: torch.Tensor, warmup_steps: int, measure_steps: int, device: str) -> list[float]:
    """Return this rank's all-reduce time in milliseconds for each measured step."""
    for _ in range(warmup_steps):
        dist.all_reduce(data, async_op=False)

    synchronize(device)

    timings = []
    for _ in range(measure_steps):
        dist.barrier()
        synchronize(device)
        start_time = timeit.default_timer()
        dist.all_reduce(data, async_op=False)
        synchronize(device)
        elapsed = timeit.default_timer() - start_time
        timings.append(elapsed * 1000)

    return timings


def summarize(times_per_rank: list[list[float]], size_bytes: int) -> dict:
    """Combine the timings in ms, indexed [rank][step], into the numbers to report.

    A step takes as long as its slowest rank. Throughput is data size / mean step time.
    """
    step_times = [max(times) for times in zip(*times_per_rank, strict=True)]
    mean_ms = statistics.mean(step_times)
    return {
        "mean_ms": mean_ms,
        "std_ms": statistics.stdev(step_times) if len(step_times) > 1 else 0.0,
        "throughput_gb_per_s": size_bytes / 1e9 / (mean_ms / 1e3),
    }


def worker(rank: int, config: Config) -> None:
    """Entry point of each process; mp.spawn passes rank as the first argument."""
    device = setup(rank, config.world_size, config.device)

    elements = config.size_mb * 1000000 // 4
    data = torch.randint(0, 10, (elements,)).to(device=device, dtype=torch.float32)

    timings = time_all_reduce(data, config.warmup_steps, config.measure_steps, device)

    times_per_rank: list = [None] * config.world_size
    dist.all_gather_object(times_per_rank, timings)
    if rank == 0:
        write_results(config, config.device, times_per_rank)

    cleanup()


def write_results(config: Config, device: str, times_per_rank: list[list[float]]) -> None:
    """Write the run directory. Call on rank 0 only."""
    settings = {**dataclasses.asdict(config), "backend": config.backend}
    hardware = device_info(device)
    result = {"status": "ok", **summarize(times_per_rank, config.size_bytes)}
    logger = RunLogger(config.run_dir, {**settings, **hardware})
    for step, times in enumerate(zip(*times_per_rank, strict=True)):
        logger.log({"step": step, "times_ms": list(times)})  # one entry per rank
    logger.finish({"group": config.group, "backend": config.backend, "world_size": config.world_size, "size_mb": config.size_mb, **hardware, **result})
    print(result, flush=True)
    print(f"wrote {logger.run_dir}")


def parse_args() -> Config:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--world-size", type=int, required=True, help="number of processes (one GPU each): 2, 4 or 6")
    parser.add_argument("--size-mb", type=int, required=True, help="tensor size in MB: 1, 10, 100 or 1000")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--measure-steps", type=int, default=20)
    parser.add_argument("--device", choices=list(BACKENDS), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--group", default="all_reduce")
    parser.add_argument("--run-name", default=None, help="default: <group>-<backend>-gpus=<world_size>-size=<size_mb>MB")
    args = parser.parse_args()

    # Checked here so that a bad config fails before any process is spawned.
    if args.device == "cuda" and torch.cuda.device_count() < args.world_size:
        parser.error(f"--world-size {args.world_size} needs {args.world_size} GPUs, found {torch.cuda.device_count()}")
    args.run_name = args.run_name or f"{args.group}-{BACKENDS[args.device]}-gpus={args.world_size}-size={args.size_mb}MB"
    config = Config(**vars(args))
    if config.run_dir.exists():
        parser.error(f"{config.run_dir} already exists; pick another --run-name")
    return config


def main() -> None:
    config = parse_args()
    mp.spawn(fn=worker, args=(config,), nprocs=config.world_size, join=True)


if __name__ == "__main__":
    main()

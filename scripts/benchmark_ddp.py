"""Benchmark a training step of the Transformer LM under DDP, on a single node.

--ddp selects how the gradients are averaged:
    naive    one all-reduce per parameter, after backward (naive_ddp_benchmarking)
    flat     one all-reduce of all gradients joined together, after backward (minimal_ddp_flat_benchmarking)
    overlap  one all-reduce per parameter, started during backward (ddp_overlap_individual_parameters_benchmarking)
    fsdp     fully sharded: all-gather weights before use, reduce-scatter gradients during backward (fsdp_accounting)

Measures the total time per training step and the time spent communicating gradients after
backward. With overlap, communication that ran during backward is not in the second number, so
compare overlap and fsdp with the others by step time only. Each rank is its own process with its own GPU
and its own batch: --batch-size is per GPU. The backend is NCCL on CUDA and Gloo on CPU
(debugging only).

Rank 0 writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}. The default run
name is <group>-<size>-<backend>-gpus=<world_size>-ctx=<context_length>-batch=<batch_size>[-flat|-overlap|-fsdp][-nsys].
If any rank runs out of GPU memory, summary.json has status "oom" and the exit code is 1.

With --nsys (CUDA only), the script re-runs itself under Nsight Systems, capturing only the
measured steps of all ranks, and also writes profile.nsys-rep and stats/ into the run directory,
whose name then ends in -nsys. Each phase of a step has an NVTX range, and with fsdp so does the
forward pass of each sharded layer ("forward <layer name>"). Profiling adds overhead, so don't
report timings from these runs.

Examples:
    uv run --frozen python -m scripts.benchmark_ddp --size tiny --device cpu --context-length 32 --runs-dir /tmp/runs
    uv run --frozen python -m scripts.benchmark_ddp --size large
    uv run --frozen python -m scripts.benchmark_ddp --size large --ddp overlap
    uv run --frozen python -m scripts.benchmark_ddp --size large --ddp overlap --measure-steps 3 --nsys --nsys-bin /path/to/nsys
    uv run --frozen python -m scripts.benchmark_ddp --size xl --ddp fsdp --measure-steps 3 --nsys --nsys-bin /path/to/nsys
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import os
import pathlib
import statistics
import subprocess
import sys
import time
import timeit

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn

from cs336_basics.nn_utils import cross_entropy
from cs336_systems.ddp import NaiveDDP, OverlapDDP
from cs336_systems.fsdp import FSDP
from cs336_systems.tracking import RunLogger
from scripts.benchmark import (
    MEASURE_RANGE,
    MODEL_SIZES,
    NSYS_CHILD_ENV,
    NSYS_STATS_REPORTS,
    BenchmarkConfig,
    build_model,
    build_optimizer,
    device_info,
    nsys_env,
    nvtx_range,
    peak_memory_bytes,
    random_batch,
    synchronize,
)
from scripts.benchmark_all_reduce import BACKENDS, cleanup, setup

# Table 1 of the handout, plus a small model for debugging on CPU.
SIZES = {"tiny": dict(d_model=64, d_ff=256, num_layers=2, num_heads=4), **MODEL_SIZES}

# --ddp choices -> function that wraps the model.
DDP_VERSIONS = {"naive": NaiveDDP, "flat": functools.partial(NaiveDDP, flat_gradient=True), "overlap": OverlapDDP, "fsdp": FSDP}

# How long each rank stays alive after the measured steps under --nsys. A rank that exits too soon
# loses its GPU trace, because nsys collects the data only once the captured range has ended.
NSYS_COLLECT_SECONDS = 15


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
    ddp: str  # key of DDP_VERSIONS
    nsys: bool  # profile the measured steps with Nsight Systems
    nsys_bin: str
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
        """The config that scripts.benchmark's build_model, build_optimizer and random_batch take."""
        return BenchmarkConfig(**SIZES[self.size], size=self.size, context_length=self.context_length, batch_size=self.batch_size, device=device)


@dataclasses.dataclass(frozen=True)
class StepTime:
    """One rank's timings of one training step."""

    step_ms: float  # the whole step, communication included
    comm_ms: float  # gradient communication after backward (with overlap: only what is left by then)


def timed_step(model: NaiveDDP | OverlapDDP | FSDP, optimizer: torch.optim.Optimizer, x: Tensor, y: Tensor, device: str) -> StepTime:
    """Run one DDP training step on this rank's batch and time it."""
    model.zero_grad()

    dist.barrier()
    synchronize(device)

    training_start_time = timeit.default_timer()
    with nvtx_range("forward", device):
        out = model(x)
        loss = cross_entropy(out, y)

    with nvtx_range("backward", device):
        loss.backward()
        synchronize(device)

    grad_sync_start_time = timeit.default_timer()
    with nvtx_range("gradient sync", device):
        model.finish_gradient_synchronization()
        synchronize(device)

    grad_sync_time = timeit.default_timer() - grad_sync_start_time

    with nvtx_range("optimizer step", device):
        optimizer.step()
        synchronize(device)

    training_time = timeit.default_timer() - training_start_time

    return StepTime(step_ms=training_time * 1000, comm_ms=grad_sync_time * 1000)


def label_fsdp_layers(model: FSDP) -> None:
    """Give the forward pass of each sharded layer an NVTX range named after the layer.

    Registered after FSDP's own hooks, so the range starts once the layer's all-gather has been
    waited for and ends after the next all-gather has been started. A gap on the GPU between two
    ranges is time spent waiting for a weight. CUDA only.
    """

    # The hooks must return None: PyTorch would use any other value as the layer's input or output,
    # and range_push and range_pop return the range depth.
    def start_range(label: str, module: nn.Module, args: tuple) -> None:
        torch.cuda.nvtx.range_push(label)

    def end_range(module: nn.Module, args: tuple, output: Tensor) -> None:
        torch.cuda.nvtx.range_pop()

    sharded_params = {id(weight.param) for weight in model.sharded_weights}
    for name, layer in model.module.named_modules():
        if id(getattr(layer, "weight", None)) in sharded_params:
            layer.register_forward_pre_hook(functools.partial(start_range, f"forward {name}"))
            layer.register_forward_hook(end_range)


def summarize(times_per_rank: list[list[StepTime]]) -> dict[str, float]:
    """Combine the timings, indexed [rank][step], into the numbers to report.

    Each step counts its slowest rank, for the step time and the communication time separately.
    Communication time therefore includes waiting for a rank that finished backward later.
    """
    steps = list(zip(*times_per_rank, strict=True))
    step_ms = [max(t.step_ms for t in ranks) for ranks in steps]
    comm_ms = [max(t.comm_ms for t in ranks) for ranks in steps]
    step_mean_ms, comm_mean_ms = statistics.mean(step_ms), statistics.mean(comm_ms)
    return {
        "step_mean_ms": step_mean_ms,
        "step_std_ms": statistics.stdev(step_ms) if len(step_ms) > 1 else 0.0,
        "comm_mean_ms": comm_mean_ms,
        "comm_std_ms": statistics.stdev(comm_ms) if len(comm_ms) > 1 else 0.0,
        "comm_fraction": comm_mean_ms / step_mean_ms,
    }


def worker(rank: int, config: Config) -> None:
    """Entry point of each process; mp.spawn passes rank as the first argument."""
    device = setup(rank, config.world_size, config.device)
    model_config = config.model_config(device)

    torch.manual_seed(config.seed + rank)  # a different batch on each rank
    model = build_model(model_config)
    num_params = sum(p.numel() for p in model.parameters())  # before FSDP keeps only this rank's shards
    model = DDP_VERSIONS[config.ddp](model)
    if config.ddp == "fsdp" and torch.device(device).type == "cuda":
        label_fsdp_layers(model)

    optimizer = build_optimizer(model_config, model)
    x, y = random_batch(model_config)

    for _ in range(config.warmup_steps):
        timed_step(model, optimizer, x, y, device)

    times: list[StepTime] = []
    # nsys captures all ranks from the start to the end of this range, so only rank 0 opens it. The
    # other ranks can't start a step before that, because each step begins with a barrier.
    with nvtx_range(MEASURE_RANGE, device) if rank == 0 else contextlib.nullcontext():
        for _ in range(config.measure_steps):
            times.append(timed_step(model, optimizer, x, y, device))
    if config.nsys:
        time.sleep(NSYS_COLLECT_SECONDS)

    times_per_rank: list = [None] * config.world_size
    dist.all_gather_object(times_per_rank, times)
    if rank == 0:
        write_results(config, device, times_per_rank, num_params)

    cleanup()


def write_results(config: Config, device: str, times_per_rank: list[list[StepTime]], num_params: int) -> None:
    """Write the run directory. Call on rank 0 only."""
    settings = {**dataclasses.asdict(config), **SIZES[config.size], "backend": config.backend}
    hardware = device_info(device)
    result = {"status": "ok", **summarize(times_per_rank)}
    logger = RunLogger(config.run_dir, {**settings, **hardware})
    for step, times in enumerate(zip(*times_per_rank, strict=True)):
        # One list entry per rank.
        logger.log({"step": step, "step_ms": [t.step_ms for t in times], "comm_ms": [t.comm_ms for t in times]})
    logger.finish({**settings, **hardware, **result, "num_params": num_params, "peak_memory_bytes": peak_memory_bytes(device)})
    print(result, flush=True)
    print(f"wrote {logger.run_dir}")


def write_oom(config: Config) -> None:
    """Record a run in which a rank ran out of GPU memory. Called by the parent process."""
    settings = {**dataclasses.asdict(config), **SIZES[config.size], "backend": config.backend}
    hardware = device_info(config.device)
    RunLogger(config.run_dir, {**settings, **hardware}).finish({**settings, **hardware, "status": "oom"})
    print(f"OOM: {config.run_name}")


def nsys_profile(config: Config) -> None:
    """Re-run this script under nsys, then export CSV stats; everything lands in the run directory.

    Same approach as nsys_profile in scripts/benchmark.py. The child process sees NSYS_CHILD_ENV,
    runs the benchmark directly and writes the usual files. Exits with the child's return code.
    """
    config.run_dir.mkdir(parents=True)
    profile = config.run_dir / "profile.nsys-rep"
    cmd = [
        config.nsys_bin, "profile",
        "-o", str(profile.with_suffix("")),
        "--trace=cuda,nvtx",
        "--capture-range=nvtx",
        f"--nvtx-capture={MEASURE_RANGE}",
        "--capture-range-end=stop",  # keep the benchmark running so it writes summary.json
        "--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0",  # PyTorch's NVTX strings aren't registered
        "--discard-environment=true",  # keep credentials in the environment out of the report
        "--",
        sys.executable, "-m", "scripts.benchmark_ddp", *sys.argv[1:], "--run-name", config.run_name,
    ]  # fmt: skip
    print(" ".join(cmd), flush=True)
    child = subprocess.run(cmd, env=nsys_env())

    if profile.exists():
        stats_dir = config.run_dir / "stats"
        stats_dir.mkdir()
        subprocess.run(
            [config.nsys_bin, "stats", "--report", ",".join(NSYS_STATS_REPORTS), "--format", "csv", "--output", str(stats_dir / "profile"), str(profile)],
            check=True,
        )
        profile.with_suffix(".sqlite").unlink(missing_ok=True)  # intermediate export
        print(f"wrote {profile} and {stats_dir}")
    raise SystemExit(child.returncode)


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
    parser.add_argument("--ddp", choices=list(DDP_VERSIONS), default="naive", help="how the gradients are averaged (see above)")
    parser.add_argument("--nsys", action="store_true", help="profile the measured steps with Nsight Systems (CUDA only)")
    parser.add_argument("--nsys-bin", default="nsys", help="path to the nsys executable")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--group", default="naive_ddp")
    parser.add_argument("--run-name", default=None, help="default: <group>-<size>-<backend>-gpus=<world_size>-ctx=<context_length>-batch=<batch_size>[-flat|-overlap|-fsdp][-nsys]")
    args = parser.parse_args()

    # Checked here so that a bad config fails before any process is spawned.
    if args.device == "cuda" and torch.cuda.device_count() < args.world_size:
        parser.error(f"--world-size {args.world_size} needs {args.world_size} GPUs, found {torch.cuda.device_count()}")
    if args.nsys and args.device != "cuda":
        parser.error("--nsys needs --device cuda")
    suffix = ("" if args.ddp == "naive" else f"-{args.ddp}") + ("-nsys" if args.nsys else "")
    args.run_name = args.run_name or f"{args.group}-{args.size}-{BACKENDS[args.device]}-gpus={args.world_size}-ctx={args.context_length}-batch={args.batch_size}{suffix}"
    config = Config(**vars(args))
    if config.run_dir.exists() and not os.environ.get(NSYS_CHILD_ENV):  # nsys_profile already created it
        parser.error(f"{config.run_dir} already exists; pick another --run-name")
    return config


def main() -> None:
    config = parse_args()
    if config.nsys and not os.environ.get(NSYS_CHILD_ENV):
        nsys_profile(config)
    try:
        mp.spawn(fn=worker, args=(config,), nprocs=config.world_size, join=True)
    except mp.ProcessRaisedException as error:
        if "OutOfMemoryError" not in str(error):
            raise
        write_oom(config)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

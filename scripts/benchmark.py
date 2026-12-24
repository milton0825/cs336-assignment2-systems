"""End-to-end benchmarking of the cs336_basics Transformer LM.

Problem (benchmarking_script), part (a).

Each run writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}
(see cs336_systems/tracking.py). The default run name is
[<group>-]<size>-<mode>-ctx=<context_length>-warmup=<warmup_steps>.

With --nsys (CUDA only), the script re-runs itself under Nsight Systems, capturing
only the measured steps, and also writes runs/<run-name>/profile.nsys-rep plus
CSV stats (kernel and NVTX summaries) in runs/<run-name>/stats/. Add --nsys-memory to
also record CUDA memory usage and PyTorch autograd NVTX ranges; it turns off PyTorch's
caching allocator in the profiled process, so its timings are not meaningful.

Examples:
    uv run --frozen python -m scripts.benchmark --size small --mode forward
    uv run --frozen python -m scripts.benchmark --size medium --mode train --group benchmark_b
    uv run --frozen python -m scripts.benchmark --d-model 512 --d-ff 1344 --num-layers 4 --num-heads 16 --mode train --run-name tiny-train
    uv run --frozen python -m scripts.benchmark --size medium --mode forward --group nsys --nsys --nsys-bin /path/to/nsys
    uv run --frozen python -m scripts.benchmark --size medium --mode forward_backward --mixed-precision bf16
    uv run --frozen python -m scripts.benchmark --size medium --mode train --measure-steps 1 --memory-snapshot
    uv run --frozen python -m scripts.benchmark --size large --mode train --measure-steps 1 --nsys --nsys-memory
    uv run --frozen python -m scripts.benchmark --size large --mode train --context-length 2048 --checkpoint-blocks 1
    uv run --frozen python -m scripts.benchmark --size medium --mode train --compile
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import pathlib
import statistics
import subprocess
import sys
import timeit
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from typing import Literal, get_args

import torch
from einops import einsum
from jaxtyping import Bool, Float
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

import cs336_basics
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import cross_entropy, softmax
from cs336_basics.optimizer import AdamW
from cs336_systems.tracking import RunLogger

Mode = Literal["forward", "forward_backward", "train"]
MODES: tuple[Mode, ...] = get_args(Mode)

# --mixed-precision choices -> torch.autocast dtype.
AUTOCAST_DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16}

MODEL_DIMS = ("d_model", "d_ff", "num_layers", "num_heads")

# NVTX range around the measured steps; --nsys captures only this range.
MEASURE_RANGE = "measurement steps"
# Set in the environment of the benchmark process that --nsys launches under nsys.
NSYS_CHILD_ENV = "BENCHMARK_NSYS_CHILD"
NSYS_STATS_REPORTS = ("cuda_gpu_kern_sum", "nvtx_sum", "nvtx_gpu_proj_sum")
# nsys can store process environments in the .nsys-rep. --nsys runs it with
# --discard-environment=true and, as a second layer, passes the profiled process only
# these variables (everything else, e.g. cloud credentials, is dropped).
NSYS_ENV_KEEP = {"PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV"}
NSYS_ENV_KEEP_PREFIXES = ("CUDA_", "NVIDIA_", "NCCL_", "PYTORCH_", "TORCH_", "TRITON_", "OMP_", "MKL_", "LC_")

# --memory-snapshot writes this file into the run dir.
MEMORY_SNAPSHOT = "memory_snapshot.pickle"

# Table 1 of the assignment handout.
MODEL_SIZES: dict[str, dict[str, int]] = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large": dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl": dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
    "10B": dict(d_model=4608, d_ff=12288, num_layers=50, num_heads=36),
}


@dataclass
class BenchmarkConfig:
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int
    size: str = "custom"  # Table 1 preset name, or "custom" when any model dimension differs from it
    vocab_size: int = 10_000
    context_length: int = 512
    batch_size: int = 4
    mode: Mode = "train"
    warmup_steps: int = 5
    measure_steps: int = 10
    device: str = "cuda"
    seed: int = 0
    mixed_precision: str | None = None  # key of AUTOCAST_DTYPES, or None for full FP32
    # Activation checkpointing (one level, no nesting): every K consecutive blocks per
    # checkpoint call, or each block's attention and FFN sublayers separately.
    checkpoint_blocks: int | None = None
    checkpoint_sublayers: bool = False
    # torch.compile the whole model (compilation happens during the warm-up steps).
    compile: bool = False
    # AdamW hyperparameters (only used when mode == "train").
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    # Experiment tracking.
    run_name: str | None = None
    runs_dir: str = "runs"
    group: str = "default"
    # Profiling.
    nsys: bool = False
    nsys_bin: str = "nsys"
    # With nsys: also track CUDA memory usage and autograd NVTX ranges (disables the caching allocator).
    nsys_memory: bool = False
    # Write a CUDA memory snapshot of the measured steps to runs/<run-name>/memory_snapshot.pickle
    # (open it at https://pytorch.org/memory_viz).
    memory_snapshot: bool = False

    def default_run_name(self) -> str:
        name = f"{self.size}-{self.mode}-ctx={self.context_length}-warmup={self.warmup_steps}"
        if self.mixed_precision:
            name += f"-{self.mixed_precision}"
        if self.checkpoint_blocks:
            name += f"-ckpt={self.checkpoint_blocks}"
        elif self.checkpoint_sublayers:
            name += "-ckpt=sublayers"
        if self.compile:
            name += "-compiled"
        return name if self.group == "default" else f"{self.group}-{name}"


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> BenchmarkConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    model = p.add_argument_group("model")
    model.add_argument("--size", choices=MODEL_SIZES, help="Preset from Table 1; the dimension flags below override it.")
    for dim in MODEL_DIMS:
        model.add_argument(f"--{dim.replace('_', '-')}", type=int)
    model.add_argument("--vocab-size", type=int, default=10_000)

    run = p.add_argument_group("run")
    run.add_argument("--mode", choices=MODES, default="train", help="forward | forward_backward | train (fwd + bwd + optimizer step)")
    run.add_argument("--context-length", type=int, default=512)
    run.add_argument("--batch-size", type=int, default=4)
    run.add_argument("--warmup-steps", type=int, default=5)
    run.add_argument("--measure-steps", type=int, default=10)
    run.add_argument("--device", default=default_device())
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--mixed-precision", choices=AUTOCAST_DTYPES, default=None, help="run forward pass and loss under torch.autocast with this dtype (default: full FP32)")
    ckpt = run.add_mutually_exclusive_group()
    ckpt.add_argument(
        "--checkpoint-blocks",
        type=int,
        default=None,
        metavar="K",
        help="activation checkpointing: wrap every K consecutive TransformerBlocks in one torch.utils.checkpoint call (default: none)",
    )
    run.add_argument("--compile", action="store_true", help="torch.compile the whole model; compilation happens during the warm-up steps")
    ckpt.add_argument("--checkpoint-sublayers", action="store_true", help="activation checkpointing: checkpoint each block's attention and FFN sublayers separately")

    opt = p.add_argument_group("AdamW (mode=train only)")
    opt.add_argument("--lr", type=float, default=1e-3)
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.999)
    opt.add_argument("--eps", type=float, default=1e-8)
    opt.add_argument("--weight-decay", type=float, default=0.01)

    track = p.add_argument_group("experiment tracking")
    track.add_argument("--run-name", default=None, help="default: [<group>-]<size>-<mode>-ctx=<ctx>-warmup=<warmup>[-<mixed-precision>][-ckpt=<K>|-ckpt=sublayers][-compiled]")
    track.add_argument("--runs-dir", default="runs")
    track.add_argument("--group", default="default", help="experiment group, e.g. benchmark_b")

    prof = p.add_argument_group("profiling")
    prof.add_argument("--nsys", action="store_true", help="profile the measured steps with Nsight Systems; writes profile.nsys-rep and stats/ into the run dir (CUDA only)")
    prof.add_argument("--nsys-bin", default="nsys", help="path to the nsys executable")
    prof.add_argument(
        "--nsys-memory",
        action="store_true",
        help="with --nsys: also record CUDA memory usage and PyTorch autograd NVTX ranges; disables PyTorch's caching allocator in the profiled process so every tensor allocation is visible (timings not meaningful)",
    )
    prof.add_argument(
        "--memory-snapshot", action="store_true", help=f"record CUDA memory history during the measured steps and write runs/<run-name>/{MEMORY_SNAPSHOT} (CUDA only)"
    )

    args = p.parse_args()

    preset = MODEL_SIZES.get(args.size, {})
    dims = {k: getattr(args, k) if getattr(args, k) is not None else preset.get(k) for k in MODEL_DIMS}
    missing = [k for k, v in dims.items() if v is None]
    if missing:
        p.error(f"pass --size or all of the model flags (missing: {', '.join(missing)})")

    rest = {f.name: getattr(args, f.name) for f in fields(BenchmarkConfig) if f.name not in (*MODEL_DIMS, "size")}
    size = args.size if args.size and dims == preset else "custom"
    return BenchmarkConfig(**dims, size=size, **rest)


def build_model(cfg: BenchmarkConfig) -> torch.nn.Module:
    """Initialize a basics Transformer LM from the config's hyperparameters, on cfg.device."""
    model = BasicsTransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
    )
    apply_checkpointing(cfg, model)
    model = model.to(cfg.device)
    return torch.compile(model) if cfg.compile else model


class CheckpointedSegment(nn.Module):
    """Consecutive TransformerBlocks run under a single checkpoint call: only the segment's
    input is saved in the forward pass, and the blocks are recomputed in the backward pass."""

    def __init__(self, blocks: list[nn.Module]):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def _run(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, x: Tensor) -> Tensor:
        return checkpoint(self._run, x, use_reentrant=False)


class CheckpointedSublayers(nn.Module):
    """A TransformerBlock whose attention and FFN sublayers are checkpointed separately.
    Mirrors cs336_basics TransformerBlock.forward (pre-norm, residual adds)."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def _attn(self, x: Tensor) -> Tensor:
        return x + self.block.attn(self.block.ln1(x))

    def _ffn(self, x: Tensor) -> Tensor:
        return x + self.block.ffn(self.block.ln2(x))

    def forward(self, x: Tensor) -> Tensor:
        x = checkpoint(self._attn, x, use_reentrant=False)
        return checkpoint(self._ffn, x, use_reentrant=False)


def apply_checkpointing(cfg: BenchmarkConfig, model: BasicsTransformerLM) -> None:
    """Replace model.layers with checkpointed wrappers per cfg (no-op when checkpointing is off)."""
    blocks = list(model.layers)
    if cfg.checkpoint_blocks:
        k = cfg.checkpoint_blocks
        model.layers = nn.ModuleList(CheckpointedSegment(blocks[i : i + k]) for i in range(0, len(blocks), k))
    elif cfg.checkpoint_sublayers:
        model.layers = nn.ModuleList(CheckpointedSublayers(block) for block in blocks)


def build_optimizer(cfg: BenchmarkConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Return a cs336_basics AdamW over the model's parameters, using the config's AdamW hyperparameters."""
    return AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )


def random_batch(cfg: BenchmarkConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a random (inputs, next-token targets) batch on cfg.device."""
    tokens = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.context_length + 1), device=cfg.device)
    return tokens[:, :-1], tokens[:, 1:]


def synchronize(device: str) -> None:
    """Block until all queued work on `device` has finished (no-op on CPU)."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def autocast(cfg: BenchmarkConfig) -> contextlib.AbstractContextManager:
    """torch.autocast with cfg.mixed_precision's dtype, or a no-op context for full FP32."""
    if cfg.mixed_precision is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(cfg.device).type, dtype=AUTOCAST_DTYPES[cfg.mixed_precision])


@contextlib.contextmanager
def nvtx_range(name: str, device: torch.device | str) -> Iterator[None]:
    """NVTX range `name` when `device` is CUDA; a no-op elsewhere (NVTX needs a CUDA build)."""
    if torch.device(device).type == "cuda":
        with torch.cuda.nvtx.range(name):
            yield
    else:
        yield


def timed_step(
    cfg: BenchmarkConfig,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """Run one step of cfg.mode and return its wall-clock time in seconds, measured up to device sync."""
    if cfg.mode != "forward":
        model.zero_grad(set_to_none=True)

    start = timeit.default_timer()

    # Forward pass and loss run under autocast (if enabled); backward and the optimizer step run outside it.
    if cfg.mode == "forward":
        with torch.no_grad(), autocast(cfg):
            cross_entropy(model(x), y)
    else:
        with autocast(cfg):
            loss = cross_entropy(model(x), y)
        loss.backward()
        if cfg.mode == "train":
            assert optimizer is not None
            optimizer.step()

    synchronize(cfg.device)
    return timeit.default_timer() - start


def run_benchmark(cfg: BenchmarkConfig, logger: RunLogger) -> tuple[list[float], int]:
    """Run cfg.warmup_steps unmeasured steps, then time cfg.measure_steps steps.

    What a "step" contains depends on cfg.mode. Every step (warm-up included) is
    logged to metrics.jsonl. Returns the measured per-step timings in seconds,
    in step order, and the model's parameter count.
    """
    torch.manual_seed(cfg.seed)
    model = build_model(cfg)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = build_optimizer(cfg, model) if cfg.mode == "train" else None
    x, y = random_batch(cfg)
    synchronize(cfg.device)

    with nvtx_range("warm up steps", cfg.device):
        for i in range(cfg.warmup_steps):
            elapsed = timed_step(cfg, model, optimizer, x, y)
            logger.log({"step": i, "phase": "warmup", "step_time_s": elapsed})

    timings = []
    if cfg.memory_snapshot:
        torch.cuda.memory._record_memory_history(max_entries=1000000)
    with nvtx_range(MEASURE_RANGE, cfg.device):
        for i in range(cfg.measure_steps):
            elapsed = timed_step(cfg, model, optimizer, x, y)
            print(f"step {i}: {elapsed:.4f} s")
            logger.log({"step": cfg.warmup_steps + i, "phase": "measure", "step_time_s": elapsed})
            timings.append(elapsed)

    if cfg.memory_snapshot:
        assert cfg.run_name is not None
        snapshot = pathlib.Path(cfg.runs_dir) / cfg.run_name / MEMORY_SNAPSHOT
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.memory._dump_snapshot(str(snapshot))
        torch.cuda.memory._record_memory_history(enabled=None)
        print(f"wrote memory snapshot {snapshot}")

    return timings, num_params


def summarize(cfg: BenchmarkConfig, timings: list[float]) -> dict[str, float | int]:
    """Print and return the mean and sample standard deviation of per-step timings (given in seconds)."""
    mean = statistics.mean(timings)
    std = statistics.stdev(timings) if len(timings) > 1 else 0.0
    print(
        f"size={cfg.size} mode={cfg.mode} ctx={cfg.context_length} device={cfg.device} warmup={cfg.warmup_steps} mixed_precision={cfg.mixed_precision}: mean {mean:.4f} s, std {std:.4f} s (n={len(timings)})"
    )
    return {"mean_s": mean, "std_s": std, "n": len(timings)}


# SageMaker writes app metadata here; some images include the instance type.
SAGEMAKER_METADATA = pathlib.Path("/opt/ml/metadata/resource-metadata.json")


def instance_type() -> str | None:
    """Cloud instance type (e.g. ml.g5.4xlarge) as reported by SageMaker metadata, else None (never inferred)."""
    try:
        meta = json.loads(SAGEMAKER_METADATA.read_text())
    except (OSError, ValueError):
        return None
    return meta.get("InstanceType") or None


def host_memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def device_info(device: str) -> dict[str, str | int | None]:
    """Hardware (host, GPU) and software versions, recorded in config.json and summary.json."""
    info: dict[str, str | int | None] = {
        "instance_type": instance_type(),
        "host_cpus": os.cpu_count(),
        "host_memory_bytes": host_memory_bytes(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.device(device).type,
        "device_memory_bytes": None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    if torch.device(device).type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(device_name=props.name, device_memory_bytes=props.total_memory)
    return info


def peak_memory_bytes(device: str) -> int | None:
    return torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None


@torch.cuda.nvtx.range("scaled_dot_product_attention")
def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Scaled dot-product attention.

    This function implements Eq. 1 of the Transformer paper.

    Args:
        Q: Tensor of queries, may have any number of leading dimensions.
        K: Tensor of keys, sharing leading dimensions with Q.
        V: Tensor of values, sharding leading dimensions with Q and K.
        mask: An (optional) mask of shape (..., seq_len, seq_len).
            Attention scores for positions with a mask value of `False` should
            be masked out, i.e., not affect the softmaxed attention probabilities.

    Returns:
        torch.FloatTensor of shape (..., seq_len, value_dimension)
        with the output of running your scaled dot product attention
        implementation with the provided key, query, and value tensors.
    """

    d_k = K.shape[-1]

    with nvtx_range("attention_score", Q.device):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if mask is not None:
        with nvtx_range("masking", Q.device):
            attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx_range("softmax", Q.device):
        attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension

    with nvtx_range("final_matmul", Q.device):
        return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


def nsys_env() -> dict[str, str]:
    """The environment for the nsys-profiled process: an allowlist of os.environ, so secrets don't end up in the report."""
    env = {k: v for k, v in os.environ.items() if k in NSYS_ENV_KEEP or k.startswith(NSYS_ENV_KEEP_PREFIXES)}
    print(f"nsys: passing {len(env)} of {len(os.environ)} environment variables to the profiled process")
    return {**env, NSYS_CHILD_ENV: "1"}


def nsys_profile(cfg: BenchmarkConfig) -> None:
    """Re-run this script under nsys, then export CSV stats; everything lands in runs/<run-name>/.

    The child process writes config/metrics/summary as usual (it sees NSYS_CHILD_ENV and
    runs the benchmark directly). Exits with the child's return code (e.g. 1 on OOM).
    """
    assert cfg.run_name is not None
    if torch.device(cfg.device).type != "cuda":
        raise SystemExit("--nsys needs a CUDA device")
    run_dir = pathlib.Path(cfg.runs_dir) / cfg.run_name
    profile = run_dir / "profile.nsys-rep"
    if (run_dir / "metrics.jsonl").exists() or profile.exists():
        raise SystemExit(f"{run_dir} already has results; pick another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        cfg.nsys_bin, "profile",
        "-o", str(profile.with_suffix("")),
        "--trace=cuda,nvtx,osrt",
        "--pytorch=functions-trace,autograd-shapes-nvtx" if cfg.nsys_memory else "--pytorch=functions-trace",
        *(["--cuda-memory-usage=true"] if cfg.nsys_memory else []),
        "--capture-range=nvtx",
        f"--nvtx-capture={MEASURE_RANGE}",
        "--capture-range-end=stop",  # keep the benchmark running so it writes summary.json
        "--env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0",  # PyTorch's NVTX strings aren't registered
        "--discard-environment=true",  # don't store any process's environment in the report (it held credentials)
        "--",
        sys.executable, sys.argv[0], *sys.argv[1:], "--run-name", cfg.run_name,
    ]  # fmt: skip
    print(" ".join(cmd))
    env = nsys_env()
    if cfg.nsys_memory:
        env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"  # nsys only sees cudaMalloc/cudaFree, not cached reuse
    child = subprocess.run(cmd, env=env)

    if profile.exists():
        stats_dir = run_dir / "stats"
        stats_dir.mkdir(exist_ok=True)
        subprocess.run(
            [cfg.nsys_bin, "stats", "--report", ",".join(NSYS_STATS_REPORTS), "--format", "csv", "--output", str(stats_dir / "profile"), str(profile)],
            check=True,
        )
        profile.with_suffix(".sqlite").unlink(missing_ok=True)  # intermediate export; regenerate with `nsys stats`
        print(f"wrote {profile} and {stats_dir}")
    raise SystemExit(child.returncode)


def main() -> None:
    cfg = parse_args()
    cfg.run_name = cfg.run_name or cfg.default_run_name()
    print(cfg)

    if cfg.memory_snapshot and torch.device(cfg.device).type != "cuda":
        raise SystemExit("--memory-snapshot needs a CUDA device")
    if cfg.checkpoint_blocks is not None and cfg.checkpoint_blocks < 1:
        raise SystemExit("--checkpoint-blocks must be >= 1")
    if cfg.nsys_memory and not cfg.nsys:
        raise SystemExit("--nsys-memory needs --nsys")
    if cfg.nsys and not os.environ.get(NSYS_CHILD_ENV):
        nsys_profile(cfg)

    # The NVTX-annotated attention is skipped under --compile so it doesn't break the compiled graph.
    if cfg.device == "cuda" and not cfg.compile:
        cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

    hardware = device_info(cfg.device)
    logger = RunLogger(pathlib.Path(cfg.runs_dir) / cfg.run_name, {**asdict(cfg), **hardware})
    try:
        timings, num_params = run_benchmark(cfg, logger)
    except torch.OutOfMemoryError:
        print(f"OOM: {cfg.run_name}")
        logger.finish({"group": cfg.group, "status": "oom", **hardware, "peak_memory_bytes": peak_memory_bytes(cfg.device), "wallclock_s": round(logger.elapsed(), 3)})
        raise SystemExit(1) from None

    logger.finish(
        {
            "group": cfg.group,
            "status": "ok",
            **hardware,
            **summarize(cfg, timings),
            "num_params": num_params,
            "peak_memory_bytes": peak_memory_bytes(cfg.device),
            "wallclock_s": round(logger.elapsed(), 3),
        }
    )
    print(f"wrote {logger.run_dir}")


if __name__ == "__main__":
    main()

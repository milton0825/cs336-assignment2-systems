"""End-to-end benchmarking of the cs336_basics Transformer LM.

Problem (benchmarking_script), part (a).

Examples:
    uv run --frozen python -m scripts.benchmark --size small --mode forward
    uv run --frozen python -m scripts.benchmark --d-model 512 --d-ff 1344 --num-layers 4 --num-heads 16 --mode train
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
import timeit

from cs336_basics.model import BasicsTransformerLM  # noqa: F401
from cs336_basics.nn_utils import cross_entropy  # noqa: F401
from cs336_basics.optimizer import AdamW  # noqa: F401

# Table 1 of the assignment handout.
MODEL_SIZES: dict[str, dict[str, int]] = {
    "small": dict(d_model=768, d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large": dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl": dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
    "10B": dict(d_model=4608, d_ff=12288, num_layers=50, num_heads=36),
}

MODES = ("forward", "forward_backward", "train")


@dataclass
class BenchmarkConfig:
    d_model: int
    d_ff: int
    num_layers: int
    num_heads: int
    size: str = "custom"  # Table 1 preset name, or "custom" when set from individual flags
    vocab_size: int = 10_000
    context_length: int = 512
    batch_size: int = 4
    mode: str = "train"
    warmup_steps: int = 5
    measure_steps: int = 10
    device: str = "cuda"
    seed: int = 0
    # AdamW hyperparameters (only used when mode == "train").
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> BenchmarkConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", choices=MODEL_SIZES, default=None, help="Preset from Table 1; individual flags below override it.")
    p.add_argument("--d-model", type=int)
    p.add_argument("--d-ff", type=int)
    p.add_argument("--num-layers", type=int)
    p.add_argument("--num-heads", type=int)
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--context-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--mode", choices=MODES, default="train", help="forward | forward_backward | train (fwd + bwd + optimizer step)")
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measure-steps", type=int, default=10)
    p.add_argument("--device", default=default_device())
    p.add_argument("--seed", type=int, default=0)
    opt = p.add_argument_group("AdamW (mode=train only)")
    opt.add_argument("--lr", type=float, default=1e-3)
    opt.add_argument("--beta1", type=float, default=0.9)
    opt.add_argument("--beta2", type=float, default=0.999)
    opt.add_argument("--eps", type=float, default=1e-8)
    opt.add_argument("--weight-decay", type=float, default=0.01)
    a = p.parse_args()

    dims = dict(MODEL_SIZES[a.size]) if a.size else {}
    for k in ("d_model", "d_ff", "num_layers", "num_heads"):
        if getattr(a, k) is not None:
            dims[k] = getattr(a, k)
    missing = [k for k in ("d_model", "d_ff", "num_layers", "num_heads") if k not in dims]
    if missing:
        p.error(f"pass --size or all of the model flags (missing: {', '.join(missing)})")

    return BenchmarkConfig(
        **dims,
        size=a.size if a.size and dims == MODEL_SIZES[a.size] else "custom",
        vocab_size=a.vocab_size,
        context_length=a.context_length,
        batch_size=a.batch_size,
        mode=a.mode,
        warmup_steps=a.warmup_steps,
        measure_steps=a.measure_steps,
        device=a.device,
        seed=a.seed,
        lr=a.lr,
        beta1=a.beta1,
        beta2=a.beta2,
        eps=a.eps,
        weight_decay=a.weight_decay,
    )


def build_model(cfg: BenchmarkConfig) -> torch.nn.Module:
    """Initialize a basics Transformer LM from the config's hyperparameters."""

    return BasicsTransformerLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        num_layers=cfg.num_layers,
        num_heads=cfg.num_heads,
        d_ff=cfg.d_ff,
    ).to(device=cfg.device)


def build_optimizer(cfg: BenchmarkConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Return a cs336_basics AdamW over the model's parameters, using the config's AdamW hyperparameters."""
    return AdamW(
        params=model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )


def random_batch(cfg: BenchmarkConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a random (inputs, targets) batch."""

    data = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.context_length+1), device=cfg.device)
    x = data[:,:-1]
    y = data[:,1:]

    return x, y


def synchronize(cfg: BenchmarkConfig) -> None:
    if cfg.device == 'cuda':
        torch.cuda.synchronize()
    elif cfg.device == "mps":
        torch.mps.synchronize()


def train_step(cfg: BenchmarkConfig, model: torch.nn.Module, optimizer: torch.optim.Optimizer|None) -> float:

    x, y = random_batch(cfg)

    if cfg.mode == "train":
        optimizer.zero_grad()
    else:
        model.zero_grad()

    start = timeit.default_timer()

    if cfg.mode == "forward":
        with torch.no_grad():
            out = model(x)
            cross_entropy(out, y)
        synchronize(cfg)
        return timeit.default_timer() - start

    out = model(x)
    loss = cross_entropy(out, y)
    loss.backward()

    if cfg.mode == 'forward_backward':
        synchronize(cfg)
        return timeit.default_timer() - start

    optimizer.step()

    synchronize(cfg)
    return timeit.default_timer() - start


def run_benchmark(cfg: BenchmarkConfig) -> list[float]:
    """Run cfg.warmup_steps unmeasured steps, then time cfg.measure_steps steps.

    What a "step" contains depends on cfg.mode. Returns the measured per-step
    timings in seconds, in step order.
    """

    model = build_model(cfg)
    optimizer = None
    if cfg.mode == "train":
        optimizer = build_optimizer(cfg, model)

    for _ in range(cfg.warmup_steps):
        train_step(cfg, model, optimizer)

    timings = []
    for i in range(cfg.measure_steps):
        elapsed = train_step(cfg, model, optimizer)
        print(f"Step {i}, {cfg.mode}: {elapsed:.4f} s")
        timings.append(elapsed)

    return timings


def summarize(cfg: BenchmarkConfig, timings: list[float]) -> None:
    """Print the mean and sample standard deviation of per-step timings (given in seconds)."""
    t = torch.tensor(timings, dtype=torch.float64)
    mean = t.mean().item()
    std = t.std().item() if len(timings) > 1 else 0.0
    print(
        f"size={cfg.size} mode={cfg.mode} ctx={cfg.context_length} device={cfg.device} "
        f"warmup={cfg.warmup_steps}: mean {mean:.4f} s, std {std:.4f} s (n={len(timings)})"
    )


def main() -> None:
    cfg = parse_args()
    print(cfg)
    timings = run_benchmark(cfg)
    summarize(cfg, timings)


if __name__ == "__main__":
    main()

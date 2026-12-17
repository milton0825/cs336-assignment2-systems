"""Benchmark cs336_basics scaled_dot_product_attention at different scales.

Problem (pytorch_attention), part (a). Runs one configuration (batch size 8 by default,
no head dimension) for --steps steps in a single loop. --mode forward times forward
passes only (inputs don't require grad). --mode forward_backward times each forward,
records the memory in use before its backward pass, then times the backward on that
same output. An out-of-memory error is recorded as status "oom" and the script exits
with code 1.

Problem (torch_compile), part (a): --compile wraps the attention function in
torch.compile. Compilation happens during the warm-up steps, so it is not timed.

Writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}. The default run
name is <group>-<mode>-d=<d_model>-seq=<seq_len>-bs=<batch_size>[-compiled].

Examples:
    uv run --frozen python -m scripts.benchmark_attention --d-model 64 --seq-len 4096
    uv run --frozen python -m scripts.benchmark_attention --d-model 64 --seq-len 4096 --mode forward
    uv run --frozen python -m scripts.benchmark_attention --d-model 64 --seq-len 4096 --compile
    uv run --frozen python -m scripts.benchmark_attention --d-model 16 --seq-len 256 --device cpu --steps 5

Sweep (each config in its own process):
    for d in 16 32 64 128; do for t in 256 1024 4096 8192 16384; do
        uv run --frozen python -m scripts.benchmark_attention --d-model $d --seq-len $t
    done; done
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import timeit

import torch

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.tracking import RunLogger
from scripts.benchmark import default_device, device_info, synchronize


def memory_allocated(device: str) -> int | None:
    return torch.cuda.memory_allocated(device) if torch.device(device).type == "cuda" else None


def peak_memory(device: str) -> int | None:
    return torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None


def reset_memory(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_benchmark(batch_size: int, seq_len: int, d_model: int, args: argparse.Namespace) -> dict:
    device = args.device
    with_backward = args.mode == "forward_backward"
    q, k, v = (torch.randn(batch_size, seq_len, d_model, device=device, requires_grad=with_backward) for _ in range(3))
    attention = torch.compile(scaled_dot_product_attention) if args.compile else scaled_dot_product_attention

    def step() -> tuple[float, float | None, int | None]:
        """One forward (and backward); returns forward seconds, backward seconds, memory before backward."""
        start = timeit.default_timer()
        out = attention(q, k, v)
        synchronize(device)
        forward_s = timeit.default_timer() - start
        if not with_backward:
            return forward_s, None, None

        memory_before_backward = memory_allocated(device)
        start = timeit.default_timer()
        out.backward(torch.ones_like(out))
        synchronize(device)
        return forward_s, timeit.default_timer() - start, memory_before_backward

    for _ in range(args.warmup):
        step()

    forward_s, backward_s, memory_before_backward = zip(*(step() for _ in range(args.steps)))

    result = {"forward_mean_s": statistics.mean(forward_s), "forward_total_s": sum(forward_s)}
    if with_backward:
        result |= {
            "backward_mean_s": statistics.mean(backward_s),
            "backward_total_s": sum(backward_s),
            "memory_before_backward_bytes": memory_before_backward[0],
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--d-model", type=int, required=True, help="head embedding dimension")
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--mode", choices=["forward", "forward_backward"], default="forward_backward")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--compile", action="store_true", help="torch.compile the attention function")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=100, help="timed steps (forward, or forward and backward)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--group", default="pytorch_attention")
    parser.add_argument("--run-name", default=None, help="default: <group>-<mode>-d=<d_model>-seq=<seq_len>-bs=<batch_size>[-compiled]")
    args = parser.parse_args()
    run_name = args.run_name or (f"{args.group}-{args.mode}-d={args.d_model}-seq={args.seq_len}-bs={args.batch_size}" + ("-compiled" if args.compile else ""))

    hardware = device_info(args.device)
    logger = RunLogger(pathlib.Path(args.runs_dir) / run_name, {**vars(args), **hardware})
    reset_memory(args.device)
    try:
        timings = run_benchmark(args.batch_size, args.seq_len, args.d_model, args)
        result = {"status": "ok", **timings}
    except torch.OutOfMemoryError:
        result = {"status": "oom"}
    result["peak_memory_bytes"] = peak_memory(args.device)
    print(result, flush=True)
    logger.log(result)
    logger.finish({"group": args.group, **hardware, **result, "wallclock_s": round(logger.elapsed(), 3)})
    print(f"wrote {logger.run_dir}")
    if result["status"] == "oom":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

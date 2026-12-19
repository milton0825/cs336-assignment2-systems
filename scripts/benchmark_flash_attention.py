"""Benchmark FlashAttention-2 (Triton forward, compiled PyTorch backward) against regular attention.

Problem (flash_benchmarking), part (a). Runs one configuration per process: one --impl,
--seq-len, --d-model and --dtype, with batch size 1 and causal masking (the handout's
settings). Inputs are generated once, before timing. Three latencies are measured, each
with triton.testing.do_bench (milliseconds):

    forward          impl(q, k, v)
    backward         out.backward(do) on one saved forward output (graph retained)
    forward_backward impl(q, k, v).backward(do)

--impl flash_triton is FlashAttentionTriton (autotuned Triton forward, torch.compile'd
backward). --impl pytorch is cs336_basics scaled_dot_product_attention with a causal mask,
not using FlashAttention. One untimed forward and backward runs first, so autotuning and
torch.compile are not timed. An out-of-memory error in a phase is recorded as that phase's
status "oom"; the run's status is then "oom" and the script exits with code 1.

On a CPU (smoke tests only) do_bench is replaced by a simple timeit loop; --impl
flash_triton needs a CUDA GPU.

Writes runs/<run-name>/{config.json, metrics.jsonl, summary.json}. The default run
name is <group>-<impl>-d=<d_model>-seq=<seq_len>-<dtype>[-causal]-bs=<batch_size>.

Examples:
    uv run --frozen python -m scripts.benchmark_flash_attention --impl flash_triton --d-model 64 --seq-len 4096
    uv run --frozen python -m scripts.benchmark_flash_attention --impl pytorch --d-model 64 --seq-len 4096 --dtype bfloat16
    uv run --frozen python -m scripts.benchmark_flash_attention --impl pytorch --d-model 16 --seq-len 128 --device cpu

Sweep (each config in its own process):
    for impl in flash_triton pytorch; do for dtype in bfloat16 float32; do
    for d in 16 32 64 128; do for t in 128 256 512 1024 2048 4096 8192 16384 32768 65536; do
        uv run --frozen python -m scripts.benchmark_flash_attention --impl $impl --dtype $dtype --d-model $d --seq-len $t
    done; done; done; done
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import timeit
from collections.abc import Callable

import torch

from cs336_basics.model import scaled_dot_product_attention
from cs336_systems.tracking import RunLogger
from scripts.benchmark import default_device, device_info, synchronize

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def peak_memory(device: str) -> int | None:
    return torch.cuda.max_memory_allocated(device) if torch.device(device).type == "cuda" else None


def reset_memory(device: str) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def make_attention(impl: str, seq_len: int, causal: bool, device: str) -> Callable:
    """Return attention(q, k, v) -> out for the chosen implementation."""
    if impl == "flash_triton":
        from cs336_systems.flash_attention_triton import FlashAttentionTriton  # Triton is only installed on Linux

        return lambda q, k, v: FlashAttentionTriton.apply(q, k, v, causal)

    # Built once, outside the timed region; True = attend.
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device)) if causal else None
    return lambda q, k, v: scaled_dot_product_attention(q, k, v, mask)


def bench_ms(fn: Callable[[], None], args: argparse.Namespace, grad_to_none: list[torch.Tensor]) -> float:
    """Mean latency of fn in milliseconds: triton.testing.do_bench on CUDA, a timeit loop otherwise."""
    if torch.device(args.device).type == "cuda":
        import triton.testing

        return triton.testing.do_bench(fn, warmup=args.warmup_ms, rep=args.rep_ms, grad_to_none=grad_to_none, return_mode="mean")

    times = []
    for _ in range(args.cpu_steps):
        for t in grad_to_none:
            t.grad = None
        start = timeit.default_timer()
        fn()
        synchronize(args.device)
        times.append((timeit.default_timer() - start) * 1e3)
    return statistics.mean(times)


def run_benchmark(args: argparse.Namespace) -> dict:
    device, dtype = args.device, DTYPES[args.dtype]
    shape = (args.batch_size, args.seq_len, args.d_model)
    q, k, v = (torch.randn(*shape, device=device, dtype=dtype, requires_grad=True) for _ in range(3))
    do = torch.randn(*shape, device=device, dtype=dtype)
    attention = make_attention(args.impl, args.seq_len, args.causal, device)
    grads = [q, k, v]

    # Untimed warm-up: autotuning (Triton forward) and torch.compile (flash backward) happen here.
    attention(q, k, v).backward(do)
    synchronize(device)

    result: dict = {}

    def phase(name: str, fn: Callable[[], None]) -> None:
        try:
            result[f"{name}_ms"] = bench_ms(fn, args, grads)
            result[f"{name}_status"] = "ok"
        except torch.OutOfMemoryError:
            result[f"{name}_ms"] = None
            result[f"{name}_status"] = "oom"
            reset_memory(device)

    phase("forward", lambda: attention(q, k, v))

    try:
        out = attention(q, k, v)  # one saved graph; every timed backward reuses it
        phase("backward", lambda: out.backward(do, retain_graph=True))
        out = None  # free the saved graph before the next phase
    except torch.OutOfMemoryError:
        result |= {"backward_ms": None, "backward_status": "oom"}
        reset_memory(device)

    phase("forward_backward", lambda: attention(q, k, v).backward(do))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--impl", choices=["flash_triton", "pytorch"], required=True)
    parser.add_argument("--d-model", type=int, required=True, help="head embedding dimension")
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--no-causal", dest="causal", action="store_false", help="disable causal masking (default: causal)")
    parser.add_argument("--warmup-ms", type=int, default=25, help="do_bench warm-up time per phase")
    parser.add_argument("--rep-ms", type=int, default=100, help="do_bench measurement time per phase")
    parser.add_argument("--cpu-steps", type=int, default=3, help="timed steps per phase on CPU (smoke tests)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--group", default="flash_benchmarking")
    parser.add_argument("--run-name", default=None, help="default: <group>-<impl>-d=<d_model>-seq=<seq_len>-<dtype>[-causal]-bs=<batch_size>")
    args = parser.parse_args()
    if args.impl == "flash_triton" and torch.device(args.device).type != "cuda":
        parser.error("--impl flash_triton needs a CUDA GPU")  # before any run dir is created
    run_name = args.run_name or (f"{args.group}-{args.impl}-d={args.d_model}-seq={args.seq_len}-{args.dtype}" + ("-causal" if args.causal else "") + f"-bs={args.batch_size}")

    hardware = device_info(args.device)
    logger = RunLogger(pathlib.Path(args.runs_dir) / run_name, {**vars(args), **hardware})
    reset_memory(args.device)
    try:
        timings = run_benchmark(args)
        oom = any(timings[f"{p}_status"] == "oom" for p in ("forward", "backward", "forward_backward"))
        result = {"status": "oom" if oom else "ok", **timings}
    except torch.OutOfMemoryError:  # inputs or the warm-up step did not fit
        result = {"status": "oom", "forward_ms": None, "backward_ms": None, "forward_backward_ms": None}
    result["peak_memory_bytes"] = peak_memory(args.device)
    print(result, flush=True)
    logger.log(result)
    logger.finish({"group": args.group, **hardware, **result, "wallclock_s": round(logger.elapsed(), 3)})
    print(f"wrote {logger.run_dir}")
    if result["status"] == "oom":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

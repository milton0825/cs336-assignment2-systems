# Answer

## Problem (benchmarking_script): Benchmarking Script (4 points)

(a) [scripts/benchmark.py](scripts/benchmark.py)

(b)

For medium model, forward took 88.74ms and forward & backward took 276.55ms.
Standard deviation is small, at most 0.5% of mean across measurements.

| Model | Mode | Average (ms) | Std (ms) | Std / Mean (%) |
|---|---|---|---|---|
| small | forward | 31.44 | 0.10 | 0.30 |
| small | forward_backward | 97.39 | 0.11 | 0.11 |
| small | train | 109.97 | 0.22 | 0.20 |
| medium | forward | 88.74 | 0.18 | 0.20 |
| medium | forward_backward | 276.55 | 0.22 | 0.08 |
| medium | train | 314.01 | 0.38 | 0.12 |
| large | forward | 202.63 | 0.25 | 0.12 |
| large | forward_backward | 613.49 | 0.64 | 0.10 |
| large | train | 717.40 | 0.76 | 0.11 |
| xl | forward | 534.07 | 2.70 | 0.51 |
| xl | forward_backward | 1543.95 | 4.68 | 0.30 |
| xl | train | OOM | OOM | OOM |
| 10B | forward | N/A | N/A | N/A |
| 10B | forward_backward | N/A | N/A | N/A |
| 10B | train | N/A | N/A | N/A |

* NVIDIA L40S (48 GB), context length 512, batch size 4, 5 warm-up steps, 10 measured steps. Time per step in milliseconds.

(c)

With 0 warm up steps, we see significantly higher mean and standard deviation (std).
It is coming from the slower first step, which runs multiple one-time setup across layers.

GPU clock speed also ramp up with load so you see lower std with more warm up steps.

| Model | Mode | Warm-up steps | Average (ms) | Std (ms) |
|---|---|---|---|---|
| small | forward | 0 | 55.54 | 73.51 |
| small | forward | 1 | 32.25 | 0.19 |
| small | forward | 2 | 32.25 | 0.10 |
| small | train | 0 | 140.95 | 99.85 |
| small | train | 1 | 109.41 | 0.13 |
| small | train | 2 | 109.47 | 0.08 |
| medium | forward | 0 | 113.58 | 73.01 |
| medium | forward | 1 | 90.50 | 0.32 |
| medium | forward | 2 | 90.53 | 0.15 |
| medium | train | 0 | 343.02 | 96.47 |
| medium | train | 1 | 312.49 | 0.51 |
| medium | train | 2 | 312.13 | 0.34 |

* NVIDIA L40S (48 GB), context length 512, batch size 4, 10 measured steps. Time per step in milliseconds.

## Problem (nsys_profile): Nsight Systems Profiling (5 points)

(a) 

Forward pass time of a medium model at context length 512 is 88.65 ms.
It matches what we measured with Python's `timeit`, 88.74 ms.

| size | ctx | Without profiler (ms) | nsys forward, GPU avg (ms) |
|---|---|---|---|
| medium | 256 | 40.67 | 48.06 |
| medium | 512 | 88.74 | 88.65 |
| medium | 1024 | 266.39 | 262.84 |
| large | 256 | 97.28 | 97.41 |
| large | 512 | 202.63 | 205.80 |
| large | 1024 | 535.68 | 535.04 |


(b)

Forward pass spends most GPU time (59.6%) in the `ampere_sgemm_128x64_tn` kernel.
It was triggered 168 times in a forward pass.

`ampere_sgemm_128x64_tn` still occupies the most GPU time (19.4%) in a forward-backward pass.

Forward only: 
```
Time	Total Time	Instances	Avg	Med	Min	Max	StdDev	Name
59.6%	524.416 ms	1680	312.152 μs	151.744 μs	139.200 μs	564.385 μs	190.689 μs	ampere_sgemm_128x64_tn
```

Forward-backward:
```
Time	Total Time	Instances	Avg	Med	Min	Max	StdDev	Name
19.4%	528.445 ms	1680	314.550 μs	157.217 μs	143.104 μs	570.497 μs	186.912 μs	ampere_sgemm_128x64_tn
```

* This is a medium model at 512 context length.

(c)

The forward pass also spent non-trivial amount of runtime on
element-wise operations such as:

| Kernel | Source | GPU time (%) |
|---|---|---|
| `vectorized_elementwise_kernel<BUnaryFunctor<MulFunctor>>` | `attention_score`: `/ math.sqrt(d_k)` | 5.3 |
| `vectorized_elementwise_kernel<BinaryFunctor<MulFunctor>>` | FFN: `x * sigmoid(x)` and `silu(w1(x)) * w3(x)` | 4.5 |
| `vectorized_elementwise_kernel<exp_kernel_cuda>` | `softmax` (240), `cross_entropy` (10) | 4.0 |
| `elementwise_kernel<CUDAFunctor_add>` | `softmax`: `x - max` (240), `cross_entropy` (20) | 3.4 |
| `elementwise_kernel<where_kernel_impl>` | `masking`: `torch.where(mask, scores, -inf)` | 3.0 |

* Medium model, forward only, context length 512, batch size 4, 10 measured steps, NVIDIA L40S. From `runs/nsys_l40s-medium-forward-ctx=512-warmup=5/stats/profile_cuda_gpu_kern_sum.csv`; GPU time (%) is the share of all kernel time in the measured steps.

(d)

The fraction of GPU time on matrix multiplication dropped 
from 66.7% in forward pass to 49.8% in training step.

We see new backward and optimizer operations taking share for GPU time:
- Backward gradient element-wise kernels
- AdamW's element wise kernels

| Kernel | Source | GPU time (%) |
|---|---|---|
| `ampere_sgemm_128x64_tn` | Forward: all 7 linear layers per block (FFN `w1`/`w2`/`w3` and attention `q`/`k`/`v`/`output_proj`) | 17.1 |
| `vectorized_elementwise_kernel<BinaryFunctor<MulFunctor>>` | Mostly backward: autograd elementwise gradients, incl. RMSNorm `ln1`/`ln2`; plus forward FFN `x * sigmoid(x)` and `silu(w1(x)) * w3(x)` | 10.2 |
| `cutlass_80_simt_sgemm_256x128_8x4_nn_align1` | Backward: matmul gradients | 9.6 |
| `cutlass_80_simt_sgemm_256x128_8x4_nt_align1` | Backward: matmul gradients | 8.6 |
| `vectorized_elementwise_kernel<CUDAFunctor_add>` | Backward: gradient accumulation (~47%); AdamW `m`/`v` updates and `p -=` (~42%); forward residual adds and RoPE | 6.5 |
| `vectorized_elementwise_kernel<AUnaryFunctor<MulFunctor>>` | AdamW (~98%): scalar × tensor, 6 per parameter (`alpha * wd * p`, `beta_1 * m`, `(1 - beta_1) * grad`, `beta_2 * v`, `(1 - beta_2) * grad²`, `alpha_t * m_t`) | 5.9 |
| `elementwise_kernel<BinaryFunctor<DivFunctor>>` | Backward: softmax gradient (720 calls); forward: softmax `exp / sum` (240 calls) | 5.1 |
| `ampere_sgemm_128x64_nn` | Backward: matmul gradients | 4.4 |
| `cutlass_80_simt_sgemm_64x64_8x5_nt_align1` | Backward: matmul gradients | 4.3 |
| `vectorized_elementwise_kernel<neg_kernel_cuda>` | Backward: negation in gradients (~89%) | 3.0 |
| `elementwise_kernel<direct_copy_kernel_cuda>` | Backward: tensor copies (~89%); forward: attention reshapes / `final_matmul` | 2.6 |
| `vectorized_elementwise_kernel<BUnaryFunctor<MulFunctor>>` | Forward: `attention_score` `/ math.sqrt(d_k)` (59%); backward: its gradient (41%) | 2.6 |
| `elementwise_kernel<CUDAFunctor_add>` | Backward (58%); forward: softmax `x - max` (37%) | 2.2 |
| `ampere_sgemm_128x128_nt` | Backward: matmul gradients | 1.9 |
| `ampere_sgemm_128x128_nn` | Forward: `final_matmul` (attention weights · V) (53%); backward (47%) | 1.8 |
| `elementwise_kernel<where_kernel_impl>` | Backward: masked gradient (52%); forward: `masking` (48%) | 1.8 |
| `ampere_sgemm_128x128_tn` | Forward: `attention_score` (Q · Kᵀ) (42%) and `lm_head` (19%); backward (39%) | 1.7 |
| `elementwise_kernel<BinaryFunctor<MulFunctor>>` | Backward (42%); forward: RoPE (32%) and RMSNorm `ln1`/`ln2` (14%) | 1.7 |
| `reduce_kernel<sum>` | Backward: gradient reductions (84%); forward: softmax sum (12%) | 1.6 |
| `vectorized_elementwise_kernel<exp_kernel_cuda>` | Forward: softmax (93%) and `cross_entropy` | 1.2 |
| `vectorized_elementwise_kernel<sigmoid_backward_kernel_cuda>` | Backward: SiLU gradient | 1.2 |
| `vectorized_elementwise_kernel<FillFunctor>` | AdamW: `torch.zeros_like` for `m`/`v` (66%); backward: zero-filled gradients (26%) | 1.0 |

* Medium model, full training step (forward, backward, AdamW), context length 512, batch size 4, 10 measured steps, NVIDIA L40S. From `runs/nsys_l40s-medium-train-ctx=512-warmup=5/stats/profile_cuda_gpu_kern_sum.csv`; GPU time (%) is the share of all kernel time in the measured steps.

(e)

`scaled_dot_product_attention` spent 42% of GPU time on `softmax`
and 25.4% on matmul. However, `softmax` has significantly
less FLOPs per call (0.084 GFLOPs) than matmul (4.294 GFLOPs).
Time is mostly spent on I/O instead of computation.

| NVTX range | Operation | Kernel | GPU time per call (µs) | Share of `scaled_dot_product_attention` (%) | FLOPs per call (GFLOP) | Achieved TFLOP/s |
|---|---|---|---|---|---|---|
| `attention_score` | Q · Kᵀ matmul | `ampere_sgemm_128x128_tn` | 93.0 | 9.7 | 2.147 | 23.09 |
| `attention_score` | `/ sqrt(d_k)` scale | `vectorized_elementwise_kernel<BUnaryFunctor<MulFunctor>>` | 192.5 | 20.1 | 0.017 | 0.09 |
| **`attention_score` total** | | | **285.5** | **29.8** | **2.164** | **7.58** |
| **`masking`** | | | **112.5** | **11.7** | **0** | **–** |
| **`softmax`** | | | **402.6** | **42.0** | **0.084** | **0.21** |
| **`final_matmul`** | | | **150.4** | **15.7** | **2.147** | **14.28** |
| **`scaled_dot_product_attention`** | | | **959.3** | **100.0** | **4.396** | **4.58** |

* Medium model, forward pass only, context length 512, batch size 4, 10 measured steps, NVIDIA L40S. Kernels are assigned to the NVTX range whose CPU push/pop encloses their launch; GPU time per call is the kernel's average over 240 calls (24 layers × 10 steps), from `runs/nsys_l40s-medium-forward-ctx=512-warmup=5/profile.nsys-rep`.
* Range totals are sums of their kernels. The `scaled_dot_product_attention` row is the range's GPU-projected time (`profile_nvtx_gpu_proj_sum.csv`); the kernels sum to 951.0 µs, the rest is idle time between kernels.
* FLOPs are counted analytically for one call (one layer, one step), with B = 4, H = 16, S = 512, d_k = 64:
  * Each matmul: 2·B·H·S²·d_k = 2.147 GFLOP.
  * Scale: 1 FLOP per element of the B·H·S×S score tensor = 0.017 GFLOP.
  * Softmax: 5 FLOPs per element (max, subtract, exp, sum, divide) = 0.084 GFLOP.
  * Masking (`torch.where`) only selects values: 0 FLOPs.
* `final_matmul` also includes a 26.0 µs copy that makes a tensor contiguous before the weights · V matmul (124.4 µs).
* Achieved TFLOP/s = FLOPs per call / GPU time per call.

## Problem (mixed_precision_accumulation): Mixed-Precision Accumulation (1 point)

With fp16 accumulator. the error comes from rounding the running sum. 
fp16 has fewer mantissa bits so its error grows faster than fp32.

Keeping the accumulator in fp32 reduces error from 0.469% to 0.021%.

```
# Lowest error: 0.001%
tensor(10.0001)

# Highest error: 0.469%
tensor(9.9531, dtype=torch.float16)

# Error: 0.021%. Error comes from 0.01 rounding in fp16
tensor(10.0021)

# Same as above since PyTorch upcast implicitly.
tensor(10.0021)
```

Problem (benchmarking_mixed_precision): Benchmarking Mixed Precision (2 points)

(a)

- the model parameters within the autocast context? float32.
- the output of the first feed-forward layer (ToyModel.fc1)? float16.
- the output of layer norm (ToyModel.ln)? float32.
- the model’s predicted logits? float16.
- the loss? float32.
- the model’s gradients? float32.

(b)

A small variance in layer norm could underflow fp16 and a large activation
could overflow fp16.
With bf16, we should still treat layer norm differently.
fp32 and bf16 have the same number of exponent bits (8), so they can represent equally
large numbers. However, bf16 has far fewer mantissa bits (7 vs. fp32's 23 bits),
so it loses more precision when computing the mean and variance.

(c)

As model size grows, the speedup from moving to bf16 generally grows.
This is because bigger models spend a larger share of GPU time on matmul, and matmuls
run on bf16 tensor cores, which are much faster than fp32 CUDA cores.

| size | mode | FP32 (ms) | BF16 (ms) | Speedup |
|---|---|---|---|---|
| small | forward | 31.44 | 18.82 | 1.67× |
| small | forward_backward | 97.39 | 56.34 | 1.73× |
| small | train | 109.97 | 67.85 | 1.62× |
| medium | forward | 88.74 | 38.05 | 2.33× |
| medium | forward_backward | 276.55 | 135.73 | 2.04× |
| medium | train | 314.01 | 171.53 | 1.83× |
| large | forward | 202.63 | 91.67 | 2.21× |
| large | forward_backward | 613.49 | 299.00 | 2.05× |
| large | train | 717.40 | 399.61 | 1.80× |
| xl | forward | 534.07 | 200.29 | 2.67× |
| xl | forward_backward | 1543.95 | 671.26 | 2.30× |
| xl | train | OOM | OOM | – |

* L40S, context length 512, batch size 4, 5 warm-up and 10 measured steps. BF16 = `--mixed-precision bf16`
(`torch.autocast(bfloat16)` around the forward pass and loss). Speedup = FP32 time / BF16 time.

## Problem (memory_profiling): Memory Profiling (4 points)

(a)

In the forward pass, we see 24 spikes, which correspond to the
24 attention layers in the model.

In the training step, overall memory usage climbs during the
forward pass as activations are saved for the backward pass.
It peaks at the end of the forward pass and goes down
during the backward pass as activations are freed.
There are also 24 spikes during the backward pass,
which correspond to the 24 attention layers.
After the backward pass, it enters the optimizer step phase and
the memory remains flat as AdamW updates the parameters.

Forward pass, context length 1024:

![Forward, ctx 1024](runs/memory_l40s-medium-forward-ctx=1024-warmup=5/memory_timeline.png)

Full training step, context length 1024:

![Train, ctx 1024](runs/memory_l40s-medium-train-ctx=1024-warmup=5/memory_timeline.png)

* Medium model, FP32, batch size 4, one measured step after 5 warm-up steps, NVIDIA L40S. 
Snapshots: `runs/memory_l40s-medium-<mode>-ctx=<ctx>-warmup=5/memory_snapshot.pickle`.

(b)

| context length | forward peak (GB) | full training step peak (GB) |
|---|---|---|
| 128 | 1.77 | 7.01 |
| 1024 | 2.88 | 30.89 |

Medium model, FP32, batch size 4, NVIDIA L40S. Peak is `torch.cuda.max_memory_allocated` over the whole run (5 warm-up steps + 1 measured step), from `runs/memory_l40s-medium-<mode>-ctx=<ctx>-warmup=5/summary.json`.

(c)

Yes, mixed precision affects memory usage.

The forward pass with BF16 uses more memory (6.17 GB vs. 4.40 GB with FP32). The parameters stay FP32,
and autocast caches a BF16 copy of them, which adds memory overhead.

A full training step with BF16 uses less memory (25.71 GB vs. 29.51 GB) because the activations
saved for the backward pass are stored in BF16.

| mode | FP32 peak (GB) | BF16 peak (GB) |
|---|---|---|
| forward | 4.40 | 6.17 |
| full training step | 29.51 | 25.71 |

Large model, context length 512, batch size 4, 5 warm-up and 10 measured steps, NVIDIA L40S. BF16 = `--mixed-precision bf16`. Peak is `torch.cuda.max_memory_allocated` over the whole run, from `runs/benchmark_b_l40s-large-<mode>-ctx=512-warmup=5[-bf16]/summary.json`.

(d)

Large model, context length 512, batch size 4, FP32: a residual-stream tensor has shape
(batch, context length, d_model) = (4, 512, 1280), so its size is
4 × 512 × 1280 × 4 B = 10,485,760 B = 10 MiB.

(e)

The largest allocations are 80 MiB: the attention score matrix and the intermediate tensors
derived from it.

```
/mnt/custom-file-systems/efs/fs-04bf86d02daf87e14/cs336-assignment2-systems/scripts/benchmark.py:381:annotated_scaled_dot_product_attention
??:0:slot_tp_call
/mnt/custom-file-systems/efs/fs-04bf86d02daf87e14/.uv/python/cpython-3.13.18-linux-x86_64-gnu/lib/python3.13/contextlib.py:85:inner
??:0:method_vectorcall
/mnt/custom-file-systems/efs/fs-04bf86d02daf87e14/cs336-assignment2-systems/cs336-basics/cs336_basics/model.py:520:forward
```

(f)

Full training step (forward, backward, AdamW), large model, FP32, context length 512:

![Nsight Systems memory usage, train step](runs/nsys_mem_l40s-large-train-ctx=512-warmup=5/nsys_memory_train_step.png)

Top 5 operations by memory saved for backward in one `TransformerBlock` (460.73 MiB total):

| # | operation | tensor | MiB | % of block |
|---|---|---|---|---|
| 1 | `aten::exp` (attention softmax) | [4, 20, 512, 512] | 80.00 | 17.4 |
| 2 | `aten::div` (attention softmax output) | [4, 20, 512, 512] | 80.00 | 17.4 |
| 3 | `aten::bmm` (FFN `w1`) | [4, 512, 5120] | 40.00 | 8.7 |
| 4 | `aten::sigmoid` (FFN SiLU) | [4, 512, 5120] | 40.00 | 8.7 |
| 5 | `aten::mul` (FFN SiLU output) | [4, 512, 5120] | 40.00 | 8.7 |

Together they are 280 MiB (60.9%). Two more FFN tensors (`w3` output and `silu · w3`) are also 40 MiB each.

* Large model, FP32, context length 512, batch size 4, NVIDIA L40S. Layer 27's forward range, from `runs/nsys_mem_l40s-large-train-ctx=512-warmup=5/profile.nsys-rep` (`--nsys --nsys-memory`, caching allocator off). Saved = allocated inside the block and still alive when it ends; layers 5 and 18 give the same numbers.

Memory of one `TransformerBlock` during the forward and backward passes:

| phase | quantity | MiB |
|---|---|---|
| forward | memory change across the block (tensors saved for backward) | +460.73 |
| backward | saved tensors freed | −450.73 |
| backward | parameter gradients created (`.grad`, kept until the optimizer step) | +100.01 |
| backward | transient input-gradient tensors (2 × 10 MiB, freed within 1 ms after the block) | +20.00 |
| backward | net memory change across the block (sum of the three rows above) | −330.72 |
| expected | parameter gradients: 26,216,960 params × 4 B | +100.01 |

* Same profile and layer as above. Backward = the span of the block's autograd nodes (matched to its forward ops by `seq` id). Expected parameters per block: 4 · 1280² (attention) + 3 · 1280 · 5120 (FFN) + 2 · 1280 (norms) = 26,216,960.
* The block saves 460.73 MiB but its backward frees only 450.73 MiB. The other 10 MiB is the block's output (the residual stream after `x + ffn(...)`), which is also the next block's input. The next block's backward uses it last, so it is freed there, 0.57 ms before this block's backward starts.

## Problem (gradient_checkpointing): Memory-Optimal Gradient Checkpointing (4 points)

(a)

Strategy: at each nested layer we do nested checkpoint for first n-1 blocks and run the last block
```python

def recursive(x, n):
  if n == 1:
    return block(x)

  x = checkpoint(recursive, x, n-1, use_reentrant=False)
  return block(x)

recursive(x, N)
```

Peak memory is O(1): one block's residuals and a checkpoint as each nested checkpoint saves the same input. 
Compute is O(N^2): N nested layer and O(N) compute per nested layer

(b)

Strategy: checkpoint each transformer block. The peak memory usage is the residuals of one block plus
the N saved block inputs.

Reasoning: a transformer block's residuals are much larger than a checkpoint's saved input, so we should
use checkpointing to minimize the number of blocks' residuals saved at the same time to reduce the peak.

Experimentation shows that checkpointing one block has the lowest peak memory at 16.43 GB,
tied with per-sublayer checkpointing.
It is significantly lower than the peak memory without checkpointing at 29.51 GB.

| ctx | checkpointing | status | step time (s) | peak memory (GB) |
|---|---|---|---|---|
| 512 | none | ok | 0.707 | 29.51 |
| 512 | each sublayer (attn, FFN) | ok | 0.866 | 16.43 |
| 512 | each block | ok | 0.877 | 16.43 |
| 512 | every 2 blocks | ok | 0.892 | 16.79 |
| 512 | every 3 blocks | ok | 0.899 | 17.17 |

* Large model, full training step, batch 4, FP32, L40S (48 GB). Without checkpointing, ctx 2048 and 1024 OOM, so C = 512.

## Problem (pytorch_attention): PyTorch Attention Benchmarking (2 points)


(a)

We get OOM errors at sequence length 16384 for every d_model. The smallest configuration
that runs out of memory is d_model = 16, T = 16384, B = 8. The memory saved for backward after
the forward pass is:

(2·B·T² + 3·B·T·d + B·T) × 4 bytes ≈ 16 GiB

In the backward pass, the peak is roughly:

(6·B·T² + O(B·T·d)) × 4 bytes ≈ 48 GiB

which exceeds the L40S GPU memory of 44.4 GiB. The factor of 6 is measured at T = 8192, where the
peak is 12.05 GiB, or 6 T×T tensors of 2 GiB each: the 2 saved for backward, plus dP, the gradient
for `exp`, and the temporaries of the softmax divide's backward.

The memory saved for backward grows quadratically with the sequence length, since the T² term
dominates the memory footprint as the sequence length grows. To eliminate this memory cost, we
need to remove the 2·B·T² term by never materializing the full T×T matrix, with methods such
as FlashAttention.


| d_model | seq_len | status | forward (ms) | backward (ms) | memory before backward (MiB) |
|---|---|---|---|---|---|
| 16 | 256 | ok | 0.251 | 0.496 | 21.1 |
| 16 | 1024 | ok | 0.365 | 1.083 | 83.8 |
| 16 | 4096 | ok | 9.844 | 24.629 | 1054.6 |
| 16 | 8192 | ok | 38.697 | 97.146 | 4141.0 |
| 16 | 16384 | OOM | – | – | – |
| 32 | 256 | ok | 0.264 | 0.534 | 22.0 |
| 32 | 1024 | ok | 0.377 | 1.091 | 87.3 |
| 32 | 4096 | ok | 9.883 | 24.703 | 1068.6 |
| 32 | 8192 | ok | 38.832 | 97.355 | 4169.0 |
| 32 | 16384 | OOM | – | – | – |
| 64 | 256 | ok | 0.257 | 0.525 | 23.8 |
| 64 | 1024 | ok | 0.394 | 1.112 | 94.3 |
| 64 | 4096 | ok | 9.964 | 24.843 | 1096.6 |
| 64 | 8192 | ok | 39.119 | 97.701 | 4225.0 |
| 64 | 16384 | OOM | – | – | – |
| 128 | 256 | ok | 0.256 | 0.505 | 27.3 |
| 128 | 1024 | ok | 0.429 | 1.174 | 108.3 |
| 128 | 4096 | ok | 10.277 | 25.235 | 1152.6 |
| 128 | 8192 | ok | 40.176 | 99.129 | 4337.0 |
| 128 | 16384 | OOM | – | – | – |

* `cs336_basics` `scaled_dot_product_attention`, no mask, batch size 8, no head dimension, FP32, NVIDIA L40S. Mean over 100 steps after 5 warm-up steps. Memory before backward is `torch.cuda.memory_allocated` after the forward pass. From `runs/pytorch_attention_l40s-forward_backward-d=<d_model>-seq=<seq_len>-bs=8/summary.json`.

## Problem (torch_compile): Torch Compile (2 points)

(a)

| d_model | seq_len | forward, uncompiled (ms) | forward, compiled (ms) | forward speedup | backward, uncompiled (ms) | backward, compiled (ms) | backward speedup |
|---|---|---|---|---|---|---|---|
| 16 | 256 | 0.251 | 0.220 | 1.14× | 0.496 | 0.364 | 1.36× |
| 16 | 1024 | 0.365 | 0.307 | 1.19× | 1.083 | 0.803 | 1.35× |
| 16 | 4096 | 9.844 | 3.503 | 2.81× | 24.629 | 9.520 | 2.59× |
| 16 | 8192 | 38.697 | 13.318 | 2.91× | 97.146 | 37.886 | 2.56× |
| 16 | 16384 | OOM | 54.309 | – | OOM | 152.006 | – |
| 32 | 256 | 0.264 | 0.214 | 1.23× | 0.534 | 0.467 | 1.14× |
| 32 | 1024 | 0.377 | 0.314 | 1.20× | 1.091 | 0.807 | 1.35× |
| 32 | 4096 | 9.883 | 3.531 | 2.80× | 24.703 | 9.594 | 2.57× |
| 32 | 8192 | 38.832 | 13.541 | 2.87× | 97.355 | 37.937 | 2.57× |
| 32 | 16384 | OOM | 54.897 | – | OOM | 151.923 | – |
| 64 | 256 | 0.257 | 0.226 | 1.14× | 0.525 | 0.362 | 1.45× |
| 64 | 1024 | 0.394 | 0.347 | 1.14× | 1.112 | 0.820 | 1.35× |
| 64 | 4096 | 9.964 | 3.633 | 2.74× | 24.843 | 9.749 | 2.55× |
| 64 | 8192 | 39.119 | 13.739 | 2.85× | 97.701 | 38.386 | 2.55× |
| 64 | 16384 | OOM | 55.193 | – | OOM | 154.005 | – |
| 128 | 256 | 0.256 | 0.219 | 1.17× | 0.505 | 0.455 | 1.11× |
| 128 | 1024 | 0.429 | 0.381 | 1.13× | 1.174 | 0.858 | 1.37× |
| 128 | 4096 | 10.277 | 3.916 | 2.62× | 25.235 | 10.160 | 2.48× |
| 128 | 8192 | 40.176 | 14.800 | 2.71× | 99.129 | 39.747 | 2.49× |
| 128 | 16384 | OOM | 59.804 | – | OOM | 161.559 | – |

* `cs336_basics` `scaled_dot_product_attention` without and with `torch.compile`, no mask, batch size 8, no head dimension, FP32, NVIDIA L40S. Mean over 100 steps after 5 warm-up steps (compilation happens during warm-up). Speedup = uncompiled / compiled. From `runs/pytorch_attention_l40s-forward_backward-d=<d_model>-seq=<seq_len>-bs=8/summary.json` and `runs/torch_compile_l40s-forward_backward-d=<d_model>-seq=<seq_len>-bs=8-compiled/summary.json`.

(b)

Forward: compiling gives a 1.21–1.34× speedup for small to large models, but only 1.09× for xl.

Forward-backward and training: forward-backward sees a 1.29–1.36× speedup and a full training step
a 1.26–1.31× speedup for small to large models. Training gains slightly less because the AdamW
optimizer step is not compiled. For xl, forward-backward is 1.18× faster, and training runs out of
memory in both versions.

| Model | Mode | Vanilla (ms) | Compiled (ms) | Speedup |
|---|---|---|---|---|
| small | forward | 31.44 | 23.50 | 1.34× |
| small | forward_backward | 97.39 | 75.55 | 1.29× |
| small | train | 109.97 | 87.20 | 1.26× |
| medium | forward | 88.74 | 71.33 | 1.24× |
| medium | forward_backward | 276.55 | 205.07 | 1.35× |
| medium | train | 314.01 | 239.85 | 1.31× |
| large | forward | 202.63 | 167.92 | 1.21× |
| large | forward_backward | 613.49 | 449.71 | 1.36× |
| large | train | 717.40 | 546.07 | 1.31× |
| xl | forward | 534.07 | 490.21 | 1.09× |
| xl | forward_backward | 1543.95 | 1312.80 | 1.18× |
| xl | train | OOM | OOM | – |

* `BasicsTransformerLM` without and with `torch.compile(model)`, FP32, context length 512, batch size 4, NVIDIA L40S. Mean time per step over 10 measured steps after 5 warm-up steps (compilation happens during warm-up). `train` = forward + backward + AdamW step (the optimizer is not compiled). Speedup = vanilla / compiled. From `runs/benchmark_b_l40s-<size>-<mode>-ctx=512-warmup=5/summary.json` and `runs/torch_compile_b_l40s-<size>-<mode>-ctx=512-warmup=5-compiled/summary.json`.

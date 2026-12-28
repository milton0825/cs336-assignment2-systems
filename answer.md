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

## Problem (flash_benchmarking): FlashAttention-2 Benchmarking (5 points)

(a)

BF16:

| d | seq_len | forward, Triton (ms) | forward, PyTorch (ms) | forward speedup | backward, Triton (ms) | backward, PyTorch (ms) | backward speedup | fwd+bwd, Triton (ms) | fwd+bwd, PyTorch (ms) | fwd+bwd speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 128 | 0.010 | 0.034 | 3.41× | 0.037 | 0.116 | 3.10× | 0.169 | 0.421 | 2.48× |
| 16 | 256 | 0.012 | 0.036 | 3.12× | 0.040 | 0.121 | 3.06× | 0.193 | 0.409 | 2.12× |
| 16 | 512 | 0.014 | 0.042 | 3.06× | 0.036 | 0.126 | 3.55× | 0.157 | 0.431 | 2.76× |
| 16 | 1024 | 0.020 | 0.064 | 3.15× | 0.053 | 0.145 | 2.76× | 0.219 | 0.432 | 1.98× |
| 16 | 2048 | 0.032 | 0.122 | 3.79× | 0.095 | 0.221 | 2.34× | 0.231 | 0.473 | 2.05× |
| 16 | 4096 | 0.057 | 0.425 | 7.46× | 0.442 | 0.945 | 2.14× | 0.492 | 1.267 | 2.57× |
| 16 | 8192 | 0.102 | 2.887 | 28.32× | 1.834 | 6.547 | 3.57× | 1.927 | 9.281 | 4.82× |
| 16 | 16384 | 0.222 | 12.338 | 55.61× | 8.256 | 26.755 | 3.24× | 8.468 | 39.072 | 4.61× |
| 16 | 32768 | 0.685 | 48.956 | 71.43× | 32.658 | 105.842 | 3.24× | 33.210 | 154.546 | 4.65× |
| 16 | 65536 | 2.635 | OOM | – | 127.297 | OOM | – | 129.931 | OOM | – |
| 32 | 128 | 0.011 | 0.034 | 3.21× | 0.033 | 0.132 | 4.04× | 0.150 | 0.416 | 2.77× |
| 32 | 256 | 0.013 | 0.036 | 2.88× | 0.030 | 0.115 | 3.84× | 0.166 | 0.397 | 2.40× |
| 32 | 512 | 0.016 | 0.043 | 2.63× | 0.039 | 0.128 | 3.31× | 0.188 | 0.456 | 2.43× |
| 32 | 1024 | 0.022 | 0.065 | 2.95× | 0.051 | 0.204 | 3.98× | 0.175 | 0.507 | 2.89× |
| 32 | 2048 | 0.037 | 0.124 | 3.32× | 0.103 | 0.227 | 2.19× | 0.174 | 0.441 | 2.54× |
| 32 | 4096 | 0.065 | 0.427 | 6.58× | 0.447 | 0.950 | 2.12× | 0.503 | 1.279 | 2.55× |
| 32 | 8192 | 0.122 | 2.891 | 23.71× | 1.838 | 6.563 | 3.57× | 1.943 | 9.298 | 4.79× |
| 32 | 16384 | 0.269 | 11.814 | 43.91× | 7.209 | 26.321 | 3.65× | 7.450 | 38.076 | 5.11× |
| 32 | 32768 | 0.915 | 46.851 | 51.21× | 28.310 | 103.688 | 3.66× | 28.860 | 150.182 | 5.20× |
| 32 | 65536 | 3.529 | OOM | – | 128.607 | OOM | – | 131.385 | OOM | – |
| 64 | 128 | 0.011 | 0.035 | 3.09× | 0.028 | 0.119 | 4.28× | 0.140 | 0.454 | 3.25× |
| 64 | 256 | 0.013 | 0.037 | 2.94× | 0.033 | 0.124 | 3.76× | 0.158 | 0.442 | 2.80× |
| 64 | 512 | 0.017 | 0.045 | 2.66× | 0.050 | 0.121 | 2.42× | 0.174 | 0.476 | 2.74× |
| 64 | 1024 | 0.026 | 0.067 | 2.57× | 0.056 | 0.138 | 2.47× | 0.188 | 0.438 | 2.33× |
| 64 | 2048 | 0.042 | 0.129 | 3.06× | 0.113 | 0.243 | 2.15× | 0.199 | 0.490 | 2.46× |
| 64 | 4096 | 0.077 | 0.435 | 5.64× | 0.419 | 0.981 | 2.34× | 0.483 | 1.296 | 2.68× |
| 64 | 8192 | 0.148 | 2.880 | 19.43× | 1.840 | 6.549 | 3.56× | 1.962 | 9.287 | 4.73× |
| 64 | 16384 | 0.405 | 11.834 | 29.19× | 7.177 | 26.322 | 3.67× | 7.552 | 38.069 | 5.04× |
| 64 | 32768 | 1.603 | 46.696 | 29.14× | 28.044 | 103.767 | 3.70× | 29.602 | 150.263 | 5.08× |
| 64 | 65536 | 6.534 | OOM | – | 123.738 | OOM | – | 129.776 | OOM | – |
| 128 | 128 | 0.014 | 0.035 | 2.46× | 0.026 | 0.116 | 4.38× | 0.120 | 0.421 | 3.50× |
| 128 | 256 | 0.020 | 0.038 | 1.91× | 0.036 | 0.119 | 3.28× | 0.158 | 0.402 | 2.55× |
| 128 | 512 | 0.030 | 0.046 | 1.53× | 0.042 | 0.145 | 3.44× | 0.199 | 0.455 | 2.29× |
| 128 | 1024 | 0.052 | 0.064 | 1.24× | 0.055 | 0.145 | 2.62× | 0.172 | 0.469 | 2.73× |
| 128 | 2048 | 0.094 | 0.127 | 1.35× | 0.123 | 0.234 | 1.91× | 0.206 | 0.461 | 2.24× |
| 128 | 4096 | 0.182 | 0.418 | 2.30× | 0.426 | 0.947 | 2.22× | 0.585 | 1.246 | 2.13× |
| 128 | 8192 | 0.353 | 2.910 | 8.24× | 1.880 | 6.585 | 3.50× | 2.190 | 9.366 | 4.28× |
| 128 | 16384 | 0.854 | 11.893 | 13.93× | 7.352 | 26.366 | 3.59× | 8.140 | 38.178 | 4.69× |
| 128 | 32768 | 3.215 | 48.464 | 15.07× | 31.552 | 104.966 | 3.33× | 34.304 | 152.964 | 4.46× |
| 128 | 65536 | 12.498 | OOM | – | 126.345 | OOM | – | 137.720 | OOM | – |

FP32:

| d | seq_len | forward, Triton (ms) | forward, PyTorch (ms) | forward speedup | backward, Triton (ms) | backward, PyTorch (ms) | backward speedup | fwd+bwd, Triton (ms) | fwd+bwd, PyTorch (ms) | fwd+bwd speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 128 | 0.011 | 0.040 | 3.79× | 0.050 | 0.133 | 2.67× | 0.178 | 0.439 | 2.46× |
| 16 | 256 | 0.012 | 0.042 | 3.47× | 0.051 | 0.134 | 2.64× | 0.168 | 0.437 | 2.59× |
| 16 | 512 | 0.017 | 0.060 | 3.57× | 0.069 | 0.161 | 2.34× | 0.186 | 0.461 | 2.48× |
| 16 | 1024 | 0.024 | 0.074 | 3.09× | 0.061 | 0.151 | 2.47× | 0.177 | 0.445 | 2.51× |
| 16 | 2048 | 0.040 | 0.165 | 4.13× | 0.154 | 0.351 | 2.29× | 0.199 | 0.472 | 2.38× |
| 16 | 4096 | 0.073 | 0.982 | 13.53× | 0.891 | 2.620 | 2.94× | 0.952 | 3.504 | 3.68× |
| 16 | 8192 | 0.137 | 5.805 | 42.46× | 3.978 | 13.110 | 3.30× | 4.098 | 18.776 | 4.58× |
| 16 | 16384 | 0.330 | 22.539 | 68.37× | 15.093 | 51.511 | 3.41× | 15.323 | 74.094 | 4.84× |
| 16 | 32768 | 1.110 | 89.504 | 80.66× | 59.931 | 205.165 | 3.42× | 60.973 | 293.970 | 4.82× |
| 16 | 65536 | OOM | OOM | – | OOM | OOM | – | OOM | OOM | – |
| 32 | 128 | 0.012 | 0.042 | 3.59× | 0.057 | 0.125 | 2.17× | 0.183 | 0.427 | 2.33× |
| 32 | 256 | 0.014 | 0.042 | 2.90× | 0.073 | 0.139 | 1.91× | 0.192 | 0.448 | 2.33× |
| 32 | 512 | 0.020 | 0.046 | 2.36× | 0.046 | 0.134 | 2.91× | 0.196 | 0.421 | 2.15× |
| 32 | 1024 | 0.030 | 0.076 | 2.50× | 0.064 | 0.154 | 2.41× | 0.166 | 0.480 | 2.89× |
| 32 | 2048 | 0.052 | 0.197 | 3.81× | 0.230 | 0.390 | 1.70× | 0.276 | 0.470 | 1.70× |
| 32 | 4096 | 0.095 | 0.987 | 10.44× | 0.898 | 2.619 | 2.92× | 0.980 | 3.522 | 3.60× |
| 32 | 8192 | 0.182 | 5.683 | 31.22× | 3.799 | 13.033 | 3.43× | 3.952 | 18.575 | 4.70× |
| 32 | 16384 | 0.489 | 22.426 | 45.82× | 14.942 | 51.491 | 3.45× | 15.273 | 73.671 | 4.82× |
| 32 | 32768 | 1.762 | 89.143 | 50.58× | 59.265 | 204.879 | 3.46× | 61.017 | 293.618 | 4.81× |
| 32 | 65536 | OOM | OOM | – | OOM | OOM | – | OOM | OOM | – |
| 64 | 128 | 0.013 | 0.042 | 3.24× | 0.051 | 0.143 | 2.78× | 0.175 | 0.482 | 2.76× |
| 64 | 256 | 0.017 | 0.040 | 2.37× | 0.045 | 0.134 | 2.99× | 0.152 | 0.462 | 3.04× |
| 64 | 512 | 0.024 | 0.049 | 2.07× | 0.051 | 0.145 | 2.85× | 0.164 | 0.441 | 2.69× |
| 64 | 1024 | 0.039 | 0.083 | 2.16× | 0.082 | 0.160 | 1.94× | 0.227 | 0.464 | 2.05× |
| 64 | 2048 | 0.068 | 0.213 | 3.14× | 0.260 | 0.405 | 1.56× | 0.318 | 0.508 | 1.60× |
| 64 | 4096 | 0.127 | 1.059 | 8.31× | 1.014 | 2.725 | 2.69× | 1.119 | 3.702 | 3.31× |
| 64 | 8192 | 0.247 | 5.731 | 23.25× | 3.855 | 13.184 | 3.42× | 4.068 | 18.759 | 4.61× |
| 64 | 16384 | 0.815 | 22.541 | 27.65× | 15.268 | 51.876 | 3.40× | 15.982 | 74.080 | 4.64× |
| 64 | 32768 | 2.940 | 88.556 | 30.12× | 58.322 | 204.910 | 3.51× | 61.315 | 293.575 | 4.79× |
| 64 | 65536 | OOM | OOM | – | OOM | OOM | – | OOM | OOM | – |
| 128 | 128 | 0.017 | 0.038 | 2.28× | 0.039 | 0.113 | 2.91× | 0.140 | 0.406 | 2.89× |
| 128 | 256 | 0.024 | 0.043 | 1.77× | 0.048 | 0.129 | 2.66× | 0.183 | 0.439 | 2.40× |
| 128 | 512 | 0.039 | 0.054 | 1.38× | 0.061 | 0.164 | 2.70× | 0.212 | 0.438 | 2.07× |
| 128 | 1024 | 0.068 | 0.092 | 1.35× | 0.111 | 0.167 | 1.50× | 0.240 | 0.436 | 1.82× |
| 128 | 2048 | 0.130 | 0.239 | 1.84× | 0.312 | 0.452 | 1.45× | 0.428 | 0.588 | 1.37× |
| 128 | 4096 | 0.253 | 1.138 | 4.50× | 1.195 | 2.911 | 2.44× | 1.430 | 3.996 | 2.79× |
| 128 | 8192 | 0.723 | 5.908 | 8.17× | 4.190 | 13.449 | 3.21× | 4.878 | 19.223 | 3.94× |
| 128 | 16384 | 1.914 | 23.080 | 12.06× | 16.258 | 52.324 | 3.22× | 17.945 | 75.337 | 4.20× |
| 128 | 32768 | 7.343 | 91.937 | 12.52× | 64.074 | 208.186 | 3.25× | 71.642 | 299.551 | 4.18× |
| 128 | 65536 | OOM | OOM | – | OOM | OOM | – | OOM | OOM | – |

* Triton = `FlashAttentionTriton` (autotuned Triton FlashAttention-2 forward, `torch.compile`'d PyTorch backward with recomputation); PyTorch = `cs336_basics` `scaled_dot_product_attention` with a causal mask (no FlashAttention). Batch size 1, causal masking, no head dimension, NVIDIA L40S. Latencies are `triton.testing.do_bench` means (25 ms warm-up, 100 ms measurement) after one untimed forward and backward, so autotuning and compilation are not timed. backward = `out.backward(dO)` on a saved forward output; fwd+bwd = forward + backward together. Speedup = PyTorch / Triton. OOM = out of memory during the untimed warm-up forward + backward (no phase was timed). From `runs/flash_benchmarking_l40s-<impl>-d=<d>-seq=<seq_len>-<dtype>-causal-bs=1/summary.json`.

## Problem (distributed_communication_single_node): Distributed Communication (Single Node) (5 points)

Runtime grows roughly linearly with the data size per GPU. With fixed data size per GPU,
runtime with 4 GPUs is only slightly higher than with 2 GPUs because 
the GPUs communicate in parallel and each GPU works on smaller chunks
as the number of GPUs grows.

| Data size | 2 GPUs (ms) | 4 GPUs (ms) | 4 GPUs / 2 GPUs | 2 GPUs (GB/s) | 4 GPUs (GB/s) |
|---|---|---|---|---|---|
| 1 MB | 0.33 ± 0.02 | 0.38 ± 0.01 | 1.14× | 3.02 | 2.64 |
| 10 MB | 2.52 ± 0.10 | 2.92 ± 0.06 | 1.16× | 3.97 | 3.42 |
| 100 MB | 24.66 ± 1.31 | 28.40 ± 0.28 | 1.15× | 4.06 | 3.52 |
| 1 GB | 274.07 ± 18.53 | 272.02 ± 1.56 | 0.99× | 3.65 | 3.68 |

* All-reduce (sum) of a float32 tensor with NCCL on one node with 4 NVIDIA L40S GPUs, one process per GPU. Data size is the size of the tensor on each GPU (1 MB = 10^6 bytes). Mean ± standard deviation over 20 measured steps after 5 warm-up steps, where each step takes the time of its slowest rank. GB/s = data size / mean time. 6 GPUs were not measured because the machine has only 4. From `runs/all_reduce_l40s-nccl-gpus=<N>-size=<MB>MB/summary.json`.

![All-reduce runtime by data size for 2 and 4 GPUs](figures/all_reduce_l40s.png)

* Same mean times as the table. Both axes are logarithmic.

## Problem (naive_ddp_benchmarking): Naïve DDP Benchmarking (3 points)

| GPUs | Training step (ms) | Gradient communication (ms) | Rest of step (ms) | Communication share | Peak memory per GPU (GB) |
|---|---|---|---|---|---|
| 2 | 1649.0 ± 1.9 | 941.2 ± 2.3 | 707.8 | 57.1% | 29.5 |
| 4 | 1833.9 ± 1.8 | 1123.7 ± 1.9 | 710.2 | 61.3% | 29.5 |

* `large` model (969M parameters), batch size 4 per GPU, context length 512, FP32, AdamW, with NCCL on one node with 4 NVIDIA L40S GPUs, one process per GPU. Mean ± standard deviation over 10 measured steps after 5 warm-up steps. A step is forward + backward + gradient communication + optimizer step. Gradient communication is one all-reduce per parameter after the backward pass, timed with `torch.cuda.synchronize()` before and after. Both times use the slowest rank of each step. Rest of step = training step − gradient communication. Peak memory is from rank 0. From `runs/naive_ddp_l40s-large-nccl-gpus=<N>-ctx=512-batch=4/summary.json`.

## Problem (minimal_ddp_flat_benchmarking): Minimal DDP with Flat Gradients Benchmarking (2 points)

Sending all gradients in a single all-reduce took about 17% longer than sending
them individually with 2 GPUs, but about 4% less time with 4 GPUs. Batching only removes
the overhead of each call, which is negligible compared to moving the large gradients,
so it gives no consistent speedup.

| GPUs | Gradient all-reduce | Training step (ms) | Gradient communication (ms) | Rest of step (ms) | Communication share | GB/s |
|---|---|---|---|---|---|---|
| 2 | Per-parameter | 1649.0 ± 1.9 | 941.2 ± 2.3 | 707.8 | 57.1% | 4.12 |
| 2 | Flat | 1806.0 ± 51.4 | 1098.4 ± 51.3 | 707.7 | 60.8% | 3.53 |
| 4 | Per-parameter | 1833.9 ± 1.8 | 1123.7 ± 1.9 | 710.2 | 61.3% | 3.45 |
| 4 | Flat | 1783.6 ± 12.4 | 1073.5 ± 12.3 | 710.1 | 60.2% | 3.61 |

* Same setup and measurements as `naive_ddp_benchmarking`: `large` model, batch size 4 per GPU, context length 512, FP32, NCCL, NVIDIA L40S. Per-parameter = one all-reduce per parameter (the `naive_ddp_benchmarking` results). Flat = all gradients joined into one 3.88 GB tensor and all-reduced once; communication time includes the flatten and the copy back. GB/s = gradient size / mean communication time. One run per row. From `runs/naive_ddp_l40s-large-nccl-gpus=<N>-ctx=512-batch=4/summary.json` and `runs/flat_ddp_l40s-large-nccl-gpus=<N>-ctx=512-batch=4-flat/summary.json`.

## Problem (ddp_overlap_individual_parameters_benchmarking): DDP Overlapping Individual Parameters Benchmarking (1 point)

(a)

Training step with overlapping individual gradients took 12.9% less time than the naive DDP with 2 GPUs.
The speedup comes from communicating gradients while the backward pass is still running.

| GPUs | Gradient all-reduce | Training step (ms) | vs. per-parameter |
|---|---|---|---|
| 2 | Per-parameter | 1649.0 ± 1.9 | – |
| 2 | Flat | 1806.0 ± 51.4 | +9.5% |
| 2 | Overlap | 1435.7 ± 6.2 | −12.9% |
| 4 | Per-parameter | 1833.9 ± 1.8 | – |
| 4 | Flat | 1783.6 ± 12.4 | −2.7% |
| 4 | Overlap | 1608.6 ± 4.2 | −12.3% |

* Same setup as `naive_ddp_benchmarking`: `large` model, batch size 4 per GPU, context length 512, FP32, NCCL, NVIDIA L40S. Per-parameter and Flat are the results from the two problems above, where communication starts after the backward pass. Overlap = one asynchronous all-reduce per parameter, started during the backward pass as soon as its gradient is ready. Only step times are compared, because with overlap communication starts during the backward pass, so the two can't be timed separately this way. Mean ± standard deviation over 10 measured steps, one run per row. From `runs/<version>_ddp_l40s-large-nccl-gpus=<N>-ctx=512-batch=4[-flat|-overlap]/summary.json`.


(b)

Naive DDP: the all-reduces (NCCL row) start only after `backward` ends, during `gradient sync`.

![Nsight trace of naive DDP: all-reduces start after the backward pass](figures/ddp_naive_nsys.png)

Overlap DDP: the all-reduces (stream 19) run at the same time as the backward computation (stream 7).

![Nsight trace of overlap DDP: all-reduces run during the backward pass](figures/ddp_overlap_nsys.png)

* `large` model, 2 GPUs, same setup as (a), profiled with Nsight Systems (`--nsys`, 3 measured steps). Each screenshot shows one GPU. The `backward` label ends only when the GPU is idle, so in the overlap trace it also covers the all-reduces that are still running after the backward computation has finished.

## Problem (optimizer_state_sharding_accounting): Optimizer State Sharding Accounting (5 points)

(a)

Peak memory after model init is the same (3.99 GB) with and
without sharding. It is mostly parameters which are not
sharded.

Each sharded GPU's peak memory before optimizer step is roughly
4 GB less than the non-sharded GPU, which comes from memory
savings from sharded optimizer state. Each sharded GPU's
optimizer state memory at 3.8-4.0 GB is about half of
non-sharded GPU's at 7.76 GB as expected.

Sharded GPUs' peak memory after optimizer step is roughly
half of peak memory before optimizer step. The difference
is mostly activations.


Peak memory per GPU:

| Sharded | GPU | After model init (GB) | Before optimizer step (GB) | After optimizer step (GB) |
|---|---|---|---|---|
| No | both | 3.99 | 29.51 | 15.98 |
| Yes | 0 | 3.99 | 25.74 | 12.20 |
| Yes | 1 | 3.99 | 25.53 | 11.87 |

Memory allocated directly before the optimizer step, by component:

| Sharded | GPU | Parameters (GB) | Gradients (GB) | Optimizer state (GB) | Other (GB) | Total (GB) |
|---|---|---|---|---|---|---|
| No | both | 3.88 | 3.88 | 7.76 | 0.21 | 15.72 |
| Yes | 0 | 3.88 | 3.88 | 3.98 | 0.21 | 11.95 |
| Yes | 1 | 3.88 | 3.88 | 3.78 | 0.21 | 11.74 |

* `large` model (969M parameters), 2 GPUs, batch size 4 per GPU, context length 512, FP32, naive DDP, AdamW, NCCL, NVIDIA L40S. 1 GB = 10^9 bytes. Measured in one training step after 5 warm-up steps, so the optimizer state already exists before the optimizer step. The peak counter is reset at the start of the step and again right before the optimizer step: the "before" peak covers forward + backward + gradient communication, and the "after" peak covers only the optimizer step (including the parameter broadcasts when sharded). Allocated memory is the same before and after the optimizer step. Other = total − parameters − gradients − optimizer state. Without sharding, both GPUs have identical values. From `runs/sharded_optimizer_l40s-large-nccl-gpus=2-ctx=512-batch=4{,-sharded}/summary.json`.

(b)

The training step with sharded optimizer state is 50% longer
than without sharding, which comes from broadcasting
parameters across GPUs. Extra time is 820 ms for transferring
3.88 GB of parameters, roughly 4.7 GB/s. It is close to the 4.1 GB/s
measured for gradient all-reduce on 2 GPUs.

| Sharded | Training step (ms) | vs. not sharded |
|---|---|---|
| No | 1639.9 ± 2.2 | – |
| Yes | 2459.6 ± 3.3 | +50.0% |

* Same setup and runs as (a). Mean ± standard deviation over 10 measured steps, where each step takes the time of its slowest GPU. A step is forward + backward + gradient communication + optimizer step, plus the parameter broadcasts when sharded.

(c)

Memory usage should be about the same. Both approaches keep
full parameters and gradients, and shard only the optimizer state.

My approach communicates 3Ψ (all-reduce gradients 2Ψ + broadcast parameters Ψ)
while ZeRO stage 1 communicates 2Ψ (reduce-scatter gradients Ψ + all-gather parameters Ψ).

Note: Ψ is the total parameter size.

## Problem (fsdp_accounting): FSDP Accounting (5 points)

(a)

Using sharded optimizer with Naive DDP as baseline.
The peak memory is right after the forward pass finish,
so FSDP saves P-P/N from the peak.
For a `large` model on 2 GPUs, that is 1.94 GB.

During forward pass, we reduce parameter memory by roughly P - P/N,
assuming layers having full parameters is negligible.

By the end of backward pass, we reduce parameter and gradient memory by roughly
2(P - P/N), assuming layers having full parameters and gradients is
negligible.

During optimizer step, we reduce parameter and gradient memory by roughly 2(P - P/N).

N = number of ranks
P = memory of full parameters (3.88 GB for `large` model)

(b)

Communication does not complete in time for the forward pass.
From the figure below, all compute rows (e.g. `ampere_sgemm`) are empty
until the all-gather (`ncclDevKernel_AllGather`) finishes.
For example, compute is idle for 3.9 ms (+885.7 to +889.6 ms) while a 3.5 ms all-gather finishes,
and over one transformer block it is idle for about 5.8 ms out of 18.0 ms.

![Nsight trace of the FSDP forward pass: all-gather and compute kernels](figures/fsdp_large_nsys.png)

* `large` model, 2 GPUs, batch size 4 per GPU, context length 512, FP32, profiled with Nsight Systems. The screenshot shows part of the forward pass on one GPU. `ncclDevKernel_AllGather_RING_LL` is the weight all-gathers; `ampere_sgemm_128x64_tn` is matrix multiplies.

## Problem (alternate_ring_all_reduce): Alternate ring all-reduce (1 point)

Communication time is `S*(N-1)/W`. Each step transfers S bytes and there are N-1 steps.

## Problem (data_parallel_calcs): Data parallel calculations (3 points)

(a)

`12*B*D*D_FF/N_DP` FLOPs per GPU. 6 matmuls with the same size.

- (24) `2*B*D*D_FF`
- (27) `4*B*D*D_FF`
- (28) `2*B*D*D_FF`
- (29) `2*B*D*D_FF`
- (30) `2*B*D*D_FF`

(b)

Communication time is `12*(N_DP-1)/N_DP*D*D_FF/W`.
Three all-reduce operations, each transferring the same amount of data.

- (31) `4*(N_DP-1)/N_DP*D*D_FF/W`
- (32) `4*(N_DP-1)/N_DP*D*D_FF/W`
- (33) `4*(N_DP-1)/N_DP*D*D_FF/W`

(c)

We are communication bottlenecked when `N_DP > W*B/C+1`.

We are communication bottlenecked when communication time (b) >
compute time (a)/C.

A bigger batch and slower compute increase compute time, allowing more GPUs,
while a faster link reduces communication time, allowing more GPUs as well.

## Problem (fsdp_calcs): Fully sharded data parallel calculations (3 points)

(a) 

Backward pass: `12*B*D*D_FF/N_FSDP` FLOPs per GPU 
Forward pass: `6*B*D*D_FF/N_FSDP`  FLOPs per GPU

(b)

Backward pass: `12*(N_FSDP-1)/N_FSDP*D*D_FF/W`
Forward pass: `6*(N_FSDP-1)/N_FSDP*D*D_FF/W`

- (38) `2*(N_FSDP-1)/N_FSDP*D*D_FF/W`

(c)

Backward and forward pass are communication bottlenecked when `N_FSDP > W*B/C+1`.

## Problem (tp_calcs): Tensor parallel calculations (4 points)

(a)

$$
\begin{aligned}
dz^{(i)} &= dy W_3^{(i)\top} \quad (B,D)(D,\frac{D_{FF}}{N_{TP}}) \rightarrow (B,\frac{D_{FF}}{N_{TP}}) \\
dx_2^{(i)} &= dz^{(i)} * f(x_1^{(i)}) \quad (B,\frac{D_{FF}}{N_{TP}})*(B,\frac{D_{FF}}{N_{TP}}) \rightarrow (B,\frac{D_{FF}}{N_{TP}})  \\
dx_1^{(i)} &= dz^{(i)} * f'(x_1^{(i)}) * x_2^{(i)} \quad (B,\frac{D_{FF}}{N_{TP}})*(B,\frac{D_{FF}}{N_{TP}})*(B,\frac{D_{FF}}{N_{TP}}) \rightarrow (B,\frac{D_{FF}}{N_{TP}}) \\
dx^{(i)} &= dx_1^{(i)} W_1^{(i)\top} + dx_2^{(i)} W_2^{(i)\top} \quad (B,\frac{D_{FF}}{N_{TP}})(\frac{D_{FF}}{N_{TP}},D) \rightarrow  (B,D) \\
dx &= \text{all-reduce}(\{dx^{(i)}\}_{i=0}^{N_{TP}-1}) \\
dW_3^{(i)} &= z^{(i)\top} dy \quad (\frac{D_{FF}}{N_{TP}},B)(B,D) \rightarrow (\frac{D_{FF}}{N_{TP}},D) \\
dW_2^{(i)} &= x^\top dx_2^{(i)} \quad (D,B)(B,\frac{D_{FF}}{N_{TP}}) \rightarrow (D,\frac{D_{FF}}{N_{TP}}) \\
dW_1^{(i)} &= x^\top dx_1^{(i)} \quad (D,B)(B,\frac{D_{FF}}{N_{TP}}) \rightarrow (D,\frac{D_{FF}}{N_{TP}}) \\
\end{aligned}
$$

(b)

FLOPs per GPU in backward pass:

$$
\begin{aligned}
2BD\frac{D_{FF}}{N_{TP}} + 2 \times 2BD\frac{D_{FF}}{N_{TP}} + 3 \times 2BD\frac{D_{FF}}{N_{TP}} &= 12BD\frac{D_{FF}}{N_{TP}}
\end{aligned}
$$

FLOPs per GPU in forward pass:

$$
\begin{aligned}
3 \times 2BD\frac{D_{FF}}{N_{TP}}  &= 6BD\frac{D_{FF}}{N_{TP}}
\end{aligned}
$$

(c)

Backward pass:

$$
\begin{aligned}
\frac{4(N_{TP}-1)BD}{N_{TP}W}  
\end{aligned}
$$

Forward pass:

$$
\begin{aligned}
\frac{4(N_{TP}-1)BD}{N_{TP}W} 
\end{aligned}
$$

(d)

Backward pass:

$$
N_{TP} > \frac{3D_{FF}W}{C}+1
$$

Forward pass:

$$
N_{TP} > \frac{3D_{FF}W}{2C}+1
$$

## Problem (fsdp_tp_calcs): 2D parallelism calculations (6 points)

(a)

FLOPs per GPU:

$$
\frac{6BDD_{FF}}{N_{FSDP}N_{TP}} 
$$

(b)

$$
\max( \frac{6(N_{FSDP}-1)DD_{FF}}{N_{FSDP}N_{TP}W}, \frac{4(N_{TP}-1)BD}{N_{TP}N_{FSDP}W}  )
$$

(c)

$$
(1+\frac{WB}{C})(1+\frac{3D_{FF}W}{2C}) < N
$$

(d)

The collectives cannot overlap, so the communication time is the sum of the two terms in (b).
The forward pass is not communication bottlenecked when this is at most the compute time (a)/C:

$$
\frac{6(N_{FSDP}-1)DD_{FF}}{N_{FSDP}N_{TP}W} + \frac{4(N_{TP}-1)BD}{N_{FSDP}N_{TP}W} \le \frac{6BDD_{FF}}{N_{FSDP}N_{TP}C}
$$

Multiply both sides by $N_{FSDP}N_{TP}W/D$ and move the constants to the right:

$$
6D_{FF}N_{FSDP} + 4BN_{TP} \le \frac{6BD_{FF}W}{C} + 6D_{FF} + 4B
$$

The right side is fixed, so $N = N_{FSDP}N_{TP}$ is largest when the two terms on the left are equal,
each taking half of the right side:

$$
N_{FSDP} = \frac{\frac{3BD_{FF}W}{C} + 3D_{FF} + 2B}{6D_{FF}}, \quad
N_{TP} = \frac{\frac{3BD_{FF}W}{C} + 3D_{FF} + 2B}{4B}
$$

Multiplying them gives the limit:

$$
N \le \frac{\left(\frac{3BD_{FF}W}{C} + 3D_{FF} + 2B\right)^2}{24BD_{FF}}
$$

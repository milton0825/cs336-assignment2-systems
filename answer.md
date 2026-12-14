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

Problem (nsys_profile): Nsight Systems Profiling (5 points)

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
"""Run the handout's ToyModel under autocast and print the dtype of each tensor in question.

Usage:
    .venv/bin/python scripts/benchmarking_mixed_precision_a.py [--dtype float16|bfloat16] [--device cuda|mps|cpu]
"""

import argparse

import torch
import torch.nn as nn


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--in-features", type=int, default=16)
    parser.add_argument("--out-features", type=int, default=8)
    args = parser.parse_args()

    device = torch.device(args.device)
    autocast_dtype = getattr(torch, args.dtype)

    torch.manual_seed(0)
    model = ToyModel(args.in_features, args.out_features).to(device)  # FP32 parameters
    x = torch.randn(args.batch_size, args.in_features, device=device)
    y = torch.randint(0, args.out_features, (args.batch_size,), device=device)

    # Capture the outputs of fc1 and ln with forward hooks.
    outputs: dict[str, torch.Tensor] = {}
    for name in ("fc1", "ln"):
        getattr(model, name).register_forward_hook(lambda _m, _i, out, name=name: outputs.__setitem__(name, out))

    print(f"device={device.type}  autocast dtype={autocast_dtype}")
    with torch.autocast(device_type=device.type, dtype=autocast_dtype):
        param_dtypes = {n: p.dtype for n, p in model.named_parameters()}
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)

    loss.backward()

    print(f"{'input x':<34}{x.dtype}")
    for n, dt in param_dtypes.items():
        print(f"{'param ' + n + ' (in autocast)':<34}{dt}")
    print(f"{'fc1 output':<34}{outputs['fc1'].dtype}")
    print(f"{'ln output':<34}{outputs['ln'].dtype}")
    print(f"{'logits':<34}{logits.dtype}")
    print(f"{'loss':<34}{loss.dtype}")
    for n, p in model.named_parameters():
        print(f"{'grad ' + n:<34}{p.grad.dtype}")


if __name__ == "__main__":
    main()

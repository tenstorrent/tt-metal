"""Smoke data for ops1623.py: random tensors with the dump's shapes as block NN of a side root (no result of its own)."""
import os
import sys

import torch

root, b, stride = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs(f"{root}/dev", exist_ok=True)
os.makedirs(f"{root}/out", exist_ok=True)
n, c, h, d = 36096, 5376, 56, 128
torch.manual_seed(0)
mk = lambda *s: (0.5 * torch.randn(*s)).to(torch.bfloat16)  # noqa: E731
for name, shape in (("x", (n, c)), ("n1", (n, c)), ("k", (1, 1, n, h * d)), ("v", (1, 1, n, h * d)), ("kn", (1, h, n, d)),
                    (f"q-s{stride}", (1, 1, n // stride, h * d)), (f"qn-s{stride}", (1, h, n // stride, d)),
                    (f"att-s{stride}", (1, 1, n // stride, h * d)), (f"ares-s{stride}", (n // stride, c)),
                    (f"gate-s{stride}", (1, 1, n // stride, c))):
    torch.save(mk(*shape), f"{root}/dev/block{b:02d}-{name}.pt")
print("fake block written")

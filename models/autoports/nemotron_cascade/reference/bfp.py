# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU BFP8_B controls for expert and vocabulary matrices, no TT imports."""

import argparse
import ctypes
import json
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

if __package__:
    from .compare import compare
    from .goldens import Checkpoint
    from .streaming import streamed_block
else:
    from compare import compare
    from goldens import Checkpoint
    from streaming import streamed_block


def quantizer(threads):
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "bfp.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        op = ctypes.CDLL(str(lib)).bfp8
        op.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        op.restype = None

    def quantize(t):
        if t.dtype != torch.float32 or t.device.type != "cpu" or not t.is_contiguous():
            raise ValueError("BFP8_B reference expects a contiguous CPU float32 matrix")
        if t.shape[-2] % 16 or not 0 < t.numel() < 2**31:
            raise ValueError("Expected full 16-column groups and a signed int32 element count")
        out = torch.empty_like(t)
        op(out.data_ptr(), t.data_ptr(), t.numel() // t.shape[-1], t.shape[-1], threads)
        return out

    return quantize


def self_test(quantize):
    rng = torch.Generator().manual_seed(3432)
    x = torch.randn(4, 32, 157, generator=rng).bfloat16().float()
    x[0, 0, :8] = torch.tensor([1.0, 1.9921875, 1.0078125, 1.0234375, -1.0, -1.9921875, -1.0078125, -1.0234375])
    x[0, 1:16, :8] = 0
    y = quantize(x)
    # BF16 inputs have enough zero low bits to round directly after scaling.
    a = x.view(-1, 16, x.shape[-1])
    scale = torch.exp2(a.abs().amax(dim=1, keepdim=True).log2().floor() - 6)
    ref = (a / scale).round().clamp(-127, 127) * scale
    torch.testing.assert_close(y, ref.view_as(x), rtol=0, atol=0)
    # Check zero groups, flushed denormals, and saturated signed maxima.
    tiny = torch.zeros(16, 3)
    tiny[0] = torch.tensor([0.0, 1e-40, -1e-40])
    assert not quantize(tiny).any()
    assert y[0, 0, 1].item() == 127 / 64 and y[0, 0, 5].item() == -127 / 64


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("samples", nargs="+", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--fp32-residual", action="store_true")
    p.add_argument("--head-only", action="store_true", help="Compare LM heads using stock block outputs in FP32")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    quantize = quantizer(args.threads)
    self_test(quantize)
    begin = time.monotonic()
    model = Checkpoint(args.weights)
    data = [torch.load(path, weights_only=True, mmap=True) for path in args.samples]
    embed = model.weight("backbone.embeddings.weight")
    branches = ("baseline",) if args.head_only else ("baseline", "up", "both", "down")
    states = [[F.embedding(g["tokens"], embed) for g in data] for _ in branches]
    del embed
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        fields = {}
        # Each rank owns 464 channels. Splitting and padding to 480 cannot
        # change a 16-column group. Include both shared and routed experts.
        if kind == "moe" and not args.head_only:
            for name in ("up", "down"):
                key = name + "_proj"
                fields[name] = [
                    (t, t.data, quantize(t))
                    for t in (getattr(layer.mixer.experts, key), getattr(layer.mixer.shared_experts, key).weight)
                ]
        for name, hidden in zip(branches, states, strict=True):
            for op, pairs in fields.items():
                for param, full, rounded in pairs:
                    param.data = rounded if name in (op, "both") else full
            for h in hidden:
                if args.head_only:
                    h.copy_(layer(h[None], is_causal=True)[0])
                    continue
                streamed_block(layer, h)
                if not args.fp32_residual:
                    h.copy_(h.bfloat16())
        del layer, fields
        print(i, kind, round(time.monotonic() - begin, 1), flush=True)
    rms = model.weight("backbone.norm_f.weight")
    head = model.weight("lm_head.weight")
    head_q = quantize(head)
    for j, (path, g) in enumerate(zip(args.samples, data, strict=True)):
        for name, hidden in zip(branches, states, strict=True):
            x = hidden[j]
            if "positions" in g:
                x = x[g["positions"]]
            x = F.rms_norm(x, (x.shape[-1],), rms, model.config.layer_norm_epsilon)
            for head_bfp, w in enumerate((head, head_q)):
                logits = F.linear(x, w)
                results = compare(logits, g, aggregate=True)
                print(json.dumps(dict(path=path.name, experts=name, head_bfp=head_bfp, **results)), flush=True)


if __name__ == "__main__":
    main()

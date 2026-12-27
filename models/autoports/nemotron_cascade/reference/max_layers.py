# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Recover million-token FP32 boundary states using the original teacher."""

import argparse
import time
from pathlib import Path

import torch
from torch.nn.functional import embedding, scaled_dot_product_attention

from .compare import compare
from .goldens import Checkpoint
from .streaming import streamed_block


def save(x, out, name):
    p = out / (name + ".pt")
    assert not p.exists()
    tmp = p.with_suffix(".partial")
    torch.save(x, tmp)
    tmp.replace(p)


@torch.inference_mode()
def attn_suffix(layer, x, suffix, out):
    """Project all K/V, evaluating only the last query blocks.

    Right-align each 1024-query mask with the corresponding prefix.
    Using causal=True on a nonsquare SDPA would align the upper left
    instead and suppress the bulk of the available history.
    """
    attn = layer.mixer
    n = len(x)
    k = x.new_empty(n, 2, 128)
    v = torch.empty_like(k)
    for start in range(0, n, 8192):
        s = slice(start, start + 8192)
        norm = layer.norm(x[s])
        k[s] = attn.k_proj(norm).view_as(k[s])
        v[s] = attn.v_proj(norm).view_as(v[s])
    save(k, out, "k5")
    save(v, out, "v5")
    q = attn.q_proj(layer.norm(x[-suffix:])).view(suffix, 32, 128)
    for lo in range(0, suffix, 1024):
        hi = lo + 1024
        end = n - suffix + hi
        mask = torch.zeros(1024, end)
        mask[:, -1024:].masked_fill_(torch.ones(1024, 1024, dtype=torch.bool).triu(1), -torch.inf)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            for start in range(0, 32, 8):
                query = q[lo:hi, start : start + 8].transpose(0, 1).unsqueeze(0)
                j = start // 16
                keys = k[:end, j].contiguous().expand(1, 8, -1, -1)
                values = v[:end, j].contiguous().expand(1, 8, -1, -1)
                result = scaled_dot_product_attention(
                    query.contiguous(), keys, values, attn_mask=mask, scale=attn.scaling
                )
                query.copy_(result)
        del mask
        print("query", end, time.monotonic(), flush=True)
    return x[-suffix:] + attn.o_proj(q.flatten(1))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path, help="Contains original max.pt and resume.pt")
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--window", type=int, help="Reset recurrent states this many rows from the end, for controls only")
    args = p.parse_args()
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    d = args.directory
    w = args.weights
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = Checkpoint(w)
    g = torch.load(d / "max.pt", weights_only=True, mmap=True)
    s = torch.load(d / "resume.pt", weights_only=True, mmap=True)
    if not (s["resume"] == 43 and torch.equal(s["tokens"], g["tokens"]) and s["snapshot"] == str(w.resolve())):
        raise ValueError("Expected original teacher trajectory and layer 42 checkpoint")
    n = args.window or 1048576
    if len(g["tokens"]) != 1048576 or n < 1024 or n > len(g["tokens"]) or n % 1024:
        raise ValueError("Invalid maximum-context trajectory or window")
    order = [("early", 0, 5), ("tail", 43, 52)]
    if args.window:
        order.reverse()
    for label, beg, end in order:
        x = s["x"][-n:].clone() if beg else embedding(g["tokens"][-n:], model.weight("backbone.embeddings.weight"))

        def record(i):
            save(x[-16384:].clone(), out, str(i))
            print(
                i,
                label,
                "rms",
                x[-16384:].square().mean().sqrt().item(),
                "elapsed",
                time.monotonic() - start,
                flush=True,
            )

        record(beg - 1)
        for i in range(beg, end):
            layer = model.block(i)
            streamed_block(layer, x)
            del layer
            if not all(torch.isfinite(z).all() for z in x.split(8192)):
                raise ArithmeticError(f"Nonfinite result at layer {i}")
            record(i)
            if i < 5 and not args.window:
                save(x, out, "full" + str(i))
        if end == 5 and not args.window:
            x = attn_suffix(model.block(5), x, 4096, out)
            record(5)
        if end == 52:
            z = model.logits(x[-len(g["positions"]) :])
            print(
                "suffix error",
                float((g["logits"] - z).abs().max()),
                compare(z, g, aggregate=True)["overall"],
                flush=True,
            )


if __name__ == "__main__":
    main()

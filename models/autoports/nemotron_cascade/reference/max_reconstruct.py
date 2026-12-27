# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Propagate a 1024-row FP32 suffix from the captured adapter's earlier states."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn.functional import embedding, scaled_dot_product_attention

from ..tt.max_attention import logical
from .compare import compare
from .goldens import Checkpoint
from .max_mamba import propagate, rel
from .streaming import streamed_block


def load(path):
    return torch.load(path, weights_only=True, mmap=True)


def attention(layer, x, captured, length, *, replacement=None):
    """Use earlier device K,V, replacing *all* suffix queries, keys, and values in FP32."""
    rows = len(x)
    a = layer.mixer
    prefix = length - rows
    table = captured["table"].long()
    assert length % 128 == 0 and len(table) == length // 128
    assert captured["start"] <= prefix
    norm = layer.norm(x)
    q = a.q_proj(norm).view(rows, 32, 128)

    def make(name, proj):
        old = logical(captured[name], table[: prefix // 128])
        out = torch.empty(2, length, 128, dtype=torch.float32)
        out[:, :prefix].copy_(old)
        if name + "_low" in captured:
            # Reconstruct the available device prefix planes in FP32.
            # This models stored data, not omitted low × low products
            # in the device QK and attention-value contractions.
            low = logical(captured[name + "_low"], table[: prefix // 128])
            out[:, :prefix].add_(low)
        if replacement is not None:
            original = replacement[name]
            assert original.shape == (length, 2, 128) and original.dtype == torch.float32
            out[:, :prefix].copy_(original[:prefix].transpose(0, 1))
        out[:, prefix:].copy_(proj(norm).view(rows, 2, 128).transpose(0, 1))
        return out

    k = make("k", a.k_proj)
    v = make("v", a.v_proj)
    mask = torch.zeros(rows, length)
    mask[:, -rows:].masked_fill_(torch.ones(rows, rows, dtype=torch.bool).triu(1), -torch.inf)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for head in range(0, 32, 8):
            query = q[:, head : head + 8].transpose(0, 1).unsqueeze(0)
            index = head // 16
            value = scaled_dot_product_attention(
                query.contiguous(),
                k[index].expand(1, 8, -1, -1),
                v[index].expand(1, 8, -1, -1),
                attn_mask=mask,
                scale=a.scaling,
            )
            query.copy_(value)
    return x + a.o_proj(q.flatten(1))


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    model = Checkpoint(args.weights)
    gold = load(args.golden)
    total = len(gold["tokens"])
    rows = 1024
    assert torch.equal(gold["positions"], torch.arange(total - 385, total))
    exact = load(args.resume) if args.resume else None
    if exact is not None:
        assert exact["resume"] == 43 and torch.equal(exact["tokens"], gold["tokens"])
        assert exact["snapshot"] == str(args.weights.resolve())
    x = embedding(gold["tokens"][-rows:], model.weight("backbone.embeddings.weight"))
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        if kind == "linear_attention":
            pair = load(args.boundaries / f"boundary-{i}.pt")
            assert (
                pair["count"] == rows
                and pair["history"].shape == (1, 6144, 3)
                and pair["state"].shape == (1, 64, 64, 128)
            )
            x = propagate(layer, x, pair["history"], pair["state"])[0]
        elif kind == "full_attention":
            replacement = None
            if args.early_kv and i in (5, 12):
                # These CPU diagnostics come from max_layers and max_key_drift.
                # Keep the current suffix and every other state unchanged.
                root = args.early_kv
                if i == 5:
                    replacement = {key: load(root / "exact" / f"{key}5.pt") for key in ("k", "v")}
                else:
                    replacement = load(root / "suf52" / "teacher-12.pt")
                    assert replacement["weights"] == str(args.weights.resolve())
                    assert torch.equal(replacement["x"][-rows:], load(root / "middle" / "11.pt")[-rows:])
                print(json.dumps(dict(replaced_kv=i, count=total - rows)), flush=True)
            x = attention(layer, x, load(args.captures / f"attn-{i}.pt"), total, replacement=replacement)
            del replacement
        else:
            assert kind == "moe"
            streamed_block(layer, x)
        del layer
        assert x.shape == (rows, 2688) and torch.isfinite(x).all()
        observed = load(args.captures / f"residual-{i}.pt")[-rows:]
        metrics = dict(layer=i, kind=kind, rel_tt=rel(observed - x, x), elapsed=time.monotonic() - start)
        if i == 42:
            torch.save(x.clone(), args.boundaries / "reconstructed-42.pt")
            if exact is not None:
                truth = exact["x"][-rows:]
                metrics.update(
                    rel_fp32=rel(x - truth, truth),
                    rel_tt_fp32=rel(observed - truth, truth),
                    suffix_fp32=rel((x - truth)[-385:], truth[-385:]),
                    suffix_tt_fp32=rel((observed - truth)[-385:], truth[-385:]),
                )
        print(json.dumps(metrics), flush=True)
    z = model.logits(x[-385:])
    actual = load(args.captures / "observed.pt")
    torch.save(z, args.boundaries / "reconstructed.pt")
    print(
        json.dumps(
            dict(
                reconstructed=compare(z, gold, aggregate=True),
                device=compare(actual, gold, aggregate=True),
                elapsed=time.monotonic() - start,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("boundaries", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--resume", type=Path)
    p.add_argument("--early-kv", type=Path, help="Diagnostic only. Replace both earlier L5/L12 KV histories with FP32.")
    args = p.parse_args()
    if any((args.boundaries / name).exists() for name in ("reconstructed-42.pt", "reconstructed.pt")):
        raise FileExistsError("This reconstruction directory already contains results")
    run(args)

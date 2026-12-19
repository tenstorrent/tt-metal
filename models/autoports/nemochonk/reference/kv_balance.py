# SPDX-License-Identifier: Apache-2.0
"""Estimate BF16 gather bank floors on captured and periodic histories.

Use raw captured Q/K and a torch FP32 score proxy. Prediction only. Never
reorders selected rows or changes the input used by any speed measurement.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from fp32 import LOCAL, Checkpoint, snapshot_path

LAYERS = (5, 12, 21, 30, 39, 48, 57, 64)


def proxy(queries, mix, keys, prefix, offsets):
    length = len(keys)
    assert len(queries) == len(mix) == len(offsets)
    index = torch.arange(length)
    for i in range(0, len(offsets), 8):
        batch = slice(i, i + 8)
        q = queries[batch].flatten(0, 1)
        values = (q @ keys.T).relu_().view(-1, 4, length)
        scores = values.mul_(mix[batch, :, None]).sum(1)
        scores.masked_fill_(index > (prefix + offsets[batch, None]), -torch.inf)
        assert scores.isfinite().sum(1).min().item() >= 2048
        yield scores.topk(2048, sorted=False).indices


def loads(tokens):
    page = tokens // 32 + 1
    # Million page order from tt/page_order.py with page zero reserved.
    physical = torch.where(page < 32768, page ^ (page >> 7), page)
    for mode, phase in (
        ("linear", 0),
        ("low", physical),
        ("fold", physical ^ (physical >> 4) ^ (physical >> 9)),
        ("spread", physical ^ (physical >> 3) ^ (physical >> 6) ^ (physical >> 9) ^ (physical >> 12)),
    ):
        bank = (tokens ^ phase) & 7
        counts = torch.zeros(len(tokens), 8, dtype=torch.int32)
        counts.scatter_add_(1, bank, torch.ones_like(bank, dtype=torch.int32))
        assert (counts.sum(1) == 2048).all()
        yield mode, counts.max(1).values


def repeated(ckpt, layer):
    data = torch.load(LOCAL / "short" / f"layer_{layer:02d}.pt", map_location="cpu", weights_only=True, mmap=True)
    name = f"layers.{layer}.attention.indexer."
    src = F.linear(data["attention_input"], ckpt(name + "wk.weight"))
    src = F.layer_norm(src, (128,), ckpt(name + "k_norm.weight"), ckpt(name + "k_norm.bias"), 1e-6)
    assert len(src) == 512
    # Same 10% channel noise and 512-row period as dsa/check.extend,
    # fresh noise and captured queries instead of the seeded decode IDs.
    sigma = src.std(0) * 0.1
    result = torch.empty((1048576 + 32, 128))
    result[:512] = src.bfloat16()
    for offset in range(512, len(result), 8192):
        x = result[offset : offset + 8192]
        x.copy_((src[torch.arange(offset, offset + len(x)) % 512] + torch.randn_like(x) * sigma).bfloat16())
    return result[32:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=64)
    args = p.parse_args()
    assert 1 <= args.rows <= 512
    torch.set_num_threads(2)
    torch.manual_seed(7367)
    ckpt = Checkpoint(snapshot_path())
    offsets = torch.arange(args.rows) * 512 // args.rows
    costs = {}
    for layer in LAYERS:
        c = torch.load(args.capture / f"capture_{layer}_811008.pt", weights_only=True, mmap=True, map_location="cpu")
        assert c["layer"] == layer and c["prefix"] == 811008
        for name in ("captured", "periodic"):
            if name == "captured":
                keys = c["keys"].float()
                prefix = c["prefix"]
            else:
                keys = repeated(ckpt, layer)
                prefix = len(keys) - 1
            ids = torch.cat(list(proxy(c["iq"][offsets].float(), c["mix"][offsets].float(), keys, prefix, offsets)))
            assert ids.shape == (args.rows, 2048)
            for mode, load in loads(ids):
                costs.setdefault((name, mode), []).append(load)
            print(
                layer,
                name,
                {m: round(v[-1].float().mean().item(), 1) for (n, m), v in costs.items() if n == name},
                flush=True,
            )
            del keys
    print("history bank_order rows mean_rows_max p95_rows_max max_rows_max mean_floor_us")
    for (name, mode), v in costs.items():
        x = torch.cat(v).float()
        # Lower bound assuming each of 8 banks can sustain 64 GB/s.
        print(
            name,
            mode,
            len(x),
            round(x.mean().item(), 1),
            round(x.quantile(0.95).item(), 1),
            int(x.max()),
            round(x.mean().item() * 1024 / 64000, 3),
        )


if __name__ == "__main__":
    main()

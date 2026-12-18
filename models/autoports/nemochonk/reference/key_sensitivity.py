# SPDX-License-Identifier: Apache-2.0
"""Bound index quantization and conservative rescoring on real causal projections."""
import argparse
from pathlib import Path

import torch


def approximate(k):
    g = k.view(-1, 16)
    shift = torch.frexp(g.abs().amax(1, keepdim=True)).exponent - 7
    units = torch.ldexp(g.abs(), -shift)
    return torch.ldexp((units + 0.5).floor().clamp_max(127) * g.sign(), shift).view_as(k)


def busiest(ref, approx, radius):
    n, prefix = ref.shape
    assert prefix % 8192 == 0
    local = ref.reshape(n, 4, -1)
    approx = approx.reshape_as(local)
    radius = radius.reshape_as(local)
    truth = local.topk(2048).indices
    results = []
    for r in (radius, radius.view(n, 4, -1, 32).amax(-1, keepdim=True).expand(n, 4, -1, 32).reshape_as(local)):
        keep = approx + r >= (approx - r).topk(2048).values[:, :, -1:]
        assert keep.gather(2, truth).all()
        rows = keep.view(n, 4, 64, -1, 32)
        # Fraction of rank data, peak number of candidate keys and peak
        # number of touched 32-key pages on one of 256 independent cores.
        results.extend(
            (keep.float().mean(-1).amax(1), rows.sum((3, 4)).amax((1, 2)), rows.any(-1).sum(-1).amax((1, 2)))
        )
    return torch.stack(results, 1)


def study(data, n):
    prefix = data["prefix"]
    k = data["keys"].view(-1, 128)[:prefix].float()
    quant = torch.cat([approximate(s) for s in k.split(16384)])
    norm = (k - quant).norm(dim=-1)
    q = data["iq"][:n].float().reshape(n, 4, 128)
    w = data["mix"][:n].float().reshape(n, 4)

    def score(keys):
        return ((q.view(-1, 128) @ keys.T).relu_().view(n, 4, -1) * w[:, :, None]).sum(1)

    ref = score(k)
    approx = score(quant)
    radius = (q.norm(dim=-1) * w.abs()).sum(-1, keepdim=True) * norm
    delta = (ref - approx).abs()
    assert (delta <= radius + 1.0e-4).all()
    truth = ref.topk(2048).indices
    approx_top = approx.topk(2048).indices
    selected = torch.zeros_like(ref, dtype=torch.bool)
    selected.scatter_(1, truth, True)
    count = selected.gather(1, approx_top).sum(1)
    low = (approx - radius).topk(2048).values[:, -1:]
    need = approx + radius >= low
    assert need.gather(1, truth).all()
    # A common request for each selected ID is optimistic. Eight queries
    # can share the first scan but the second needs the union of candidates.
    union = need.view(n // 8, 8, -1).any(1)
    global_cost = torch.stack([count.float(), need.float().mean(1), union.float().mean(1).repeat_interleave(8)], 1)
    return torch.cat((global_cost, busiest(ref, approx, radius)), 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("--rows", type=int, default=32)
    args = p.parse_args()
    assert 8 <= args.rows <= 512 and args.rows % 8 == 0
    torch.set_num_threads(3)
    results = []
    for path in sorted(args.capture.glob("capture_*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        stats = study(data, args.rows)
        print(data["layer"], "min", stats.amin(0).tolist(), "mean", stats.mean(0).tolist(), flush=True)
        results.append(stats)
    s = torch.cat(results)
    print(
        "aggregate",
        len(s),
        "overlap>=2044",
        int((s[:, 0] >= 2044).sum()),
        "mean",
        s.mean(0).tolist(),
        "range",
        s.amin(0).tolist(),
        s.amax(0).tolist(),
    )


if __name__ == "__main__":
    main()

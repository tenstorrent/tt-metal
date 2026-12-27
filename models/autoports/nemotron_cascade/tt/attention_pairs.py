# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate K8 score error on the full-history probability mass seen by suffix queries.

Each query retains its highest-weight keys exactly, then stratifies
the remaining mass. The alignment model is approximate. Hold the values
fixed to isolate score changes. Run one layer at a time for large caches.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.autoports.nemotron_cascade.reference.face_alignment import exponent, truncate
from models.autoports.nemotron_cascade.tt.attention_alignment import grid
from models.autoports.nemotron_cascade.tt.max_attention import load, weights


def dot(q, k):
    """Pair a query with its own keys under the inferred HiFi4 model."""
    if len(q) > 16:
        return torch.cat([dot(a, b) for a, b in zip(q.split(16), k.split(16), strict=True)])
    xs = q.reshape(len(q), 1, -1, 8)
    ws = k.reshape(len(q), k.shape[1], -1, 8)
    ex = exponent(xs)
    ew = exponent(ws)
    xh = truncate(xs, ex, 6)
    wh = truncate(ws, ew, 4)
    xl = xs - xh
    wl = ws - wh
    quantum = torch.exp2(((ex + ew).amax(-1, keepdim=True) - 10).float().clamp_min(-110))
    result = 0
    for a, b, shift in ((xh, wh, 0), (xh, wl, 4), (xl, wh, 6), (xl, wl, 10)):
        product = a * b
        step = quantum * (2.0**-shift)
        result = result + ((product.abs() / step + 0.5).trunc() * step * product.sign()).sum((-2, -1))
    return result


def sample(q, k, v, rounded, absolute, start, top, draws):
    scores = q @ k.T
    scores.masked_fill_(torch.arange(len(k))[None] > absolute[:, None], -torch.inf)
    peak = scores.amax(-1, keepdim=True)
    largest = scores.masked_fill(~torch.isfinite(scores), 0).abs().amax()
    prob = ((scores - peak) * (128**-0.5)).softmax(-1)
    maximum, where = prob.topk(top, -1)
    recent = prob[:, start:].sum(-1)
    truth = prob @ v
    rounded_truth = prob @ rounded
    prob.scatter_(1, where, 0)
    cdf = prob.cumsum(-1)
    residual = cdf[:, -1:]
    target = (torch.arange(draws, dtype=torch.float32) + 0.5) / draws
    extra = torch.searchsorted(cdf, residual * target).clamp_max(len(k) - 1)
    select = torch.cat((where, extra), -1)
    mass = torch.cat((maximum, residual.expand(-1, draws) / draws), -1)
    mass = mass / mass.sum(-1, keepdim=True)
    torch.testing.assert_close(mass.sum(-1), torch.ones(len(q)), atol=2e-6, rtol=1e-6)
    return select, mass, truth, rounded_truth, recent, residual, peak, largest


def run(a, index):
    prior = load(a.history / f"residual-{index-1}.pt")
    assert prior.shape == (16384, 2688)
    pos = torch.tensor([15872, 15903, 15904, 15999, 16000, 16001, 16031, 16032, 16127, 16256, 16351, 16383])
    x = prior[pos].float()
    gain, qw, kw, vw, ow = weights(a.weights, index)
    norm = F.rms_norm(prior.float(), (2688,), gain, 1e-5)
    query = F.linear(norm[pos], qw).view(len(pos), 2, 16, 128)
    key, val = [F.linear(norm, w).view(len(prior), 2, 128).transpose(0, 1) for w in (kw, vw)]
    offset = 0
    fidelity = {}
    cache = None
    if a.full:
        cache = load(a.history / f"attn-{index}.pt")
        offset = int(cache["start"])
        assert offset + len(prior) == 1048576
        assert "k_low" in cache, "Full cache study requires recorded high and low keys"
        table = cache["table"].reshape(-1)[:8192].long()

    def metric(z, ref):
        return float((z - ref).norm() / ref.norm())

    pieces = []
    for g in range(2):
        q = query[:, g].reshape(-1, 128)
        if a.full:

            def plane(name):
                t = cache[name].reshape(2, -1, 128, 128)
                assert len(table.unique()) == len(table)
                return t[g].index_select(0, table).reshape(-1, 128).float()

            k = plane("k")
            k += plane("k_low")
            v = plane("v")
            if "v_low" in cache:
                v += plane("v_low")
            fidelity[str(g)] = dict(key=metric(k[offset:], key[g]), value=metric(v[offset:], val[g]))
            # Keep inherited prefix keys and values fixed. Use FP32
            # projections on exactly the captured suffix inputs.
            k[offset:] = key[g]
            v[offset:] = val[g]
        else:
            k, v = key[g], val[g]
        rounded = v.bfloat16().float()
        all_keys = []
        for j, block in enumerate(q.split(16)):
            indices, mass, mixed, rounded_mix, recent, remaining, peak, largest = sample(
                block, k, v, rounded, (offset + pos[j]).expand(len(block)), offset, a.top, a.draws
            )
            all_keys.append(
                (
                    block,
                    k[indices],
                    v[indices],
                    mass,
                    mixed,
                    rounded_mix,
                    recent,
                    remaining,
                    peak,
                    largest.expand(len(block)),
                )
            )
        pieces.append([torch.cat(tensors, 0) for tensors in zip(*all_keys, strict=True)])
        del k, v, rounded
        print("history", index, g, offset, flush=True)
    q, k, v, mass, mixed, rounded_mix, recent, remaining, peak, largest = [
        torch.cat(arr) for arr in zip(*pieces, strict=True)
    ]

    def join(t):
        return t.reshape(2, len(pos), 16, 128).transpose(0, 1).reshape(len(pos), 4096)

    truth = F.linear(join(mixed), ow)
    post = x + truth
    delta_v = F.linear(join(rounded_mix - mixed), ow)
    rounded_v = v.bfloat16().float()
    top = (q[:, None] * k).sum(-1)
    stats = dict(
        index=index,
        v_only=float(delta_v.norm() / post.norm()),
        start=offset,
        fidelity=fidelity,
        max_dot=float(largest.max()),
        peak=float(peak.max()),
        min_recent=float(recent.min()),
        recent=float(recent.mean()),
        tail=float(remaining.mean()),
        max_tail=float(remaining.max()),
    )
    print("coverage", json.dumps(stats), flush=True)
    result = {}

    def outcome(name, signal):
        delta = (signal - top) * (128**-0.5)
        w = (mass.log() + delta).softmax(-1)
        correction = ((w - mass).unsqueeze(-1) * v).sum(1)
        err = F.linear(join(correction), ow)
        rounded_correction = ((w - mass).unsqueeze(-1) * rounded_v).sum(1)
        with_v = F.linear(join(rounded_correction), ow) + delta_v
        weighted = (delta.abs() * mass).sum(-1)
        result[name] = dict(
            post=float(err.norm() / post.norm()),
            post_with_v=float(with_v.norm() / post.norm()),
            worst=float((err.norm(dim=1) / post.norm(dim=1)).max()),
            update=float(err.norm() / truth.norm()),
            mean_score=float(weighted.mean()),
            peak_score=float(weighted.max()),
        )

    for bq, bk in ((0, 0), (3, 0), (4, 0), (4, 4), (4, 5), (3, 5)):
        qh, ql = grid(q, bq, 8)
        kh, kl = grid(k, bk, 8)
        primary = dot(qh, kh) + dot(ql, kh)
        tag = f"q{bq}k{bk}"
        first = primary + dot(qh, kl)
        if not bk:
            outcome(tag, first)
        else:
            outcome(tag, first + dot(ql, kl))
            outcome(tag + " rounded", primary + dot((qh + ql).bfloat16().float(), kl))
        print("estimated", index, tag, result[tag]["post"], flush=True)
    print(json.dumps(dict(**stats, results=result)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[12, 19])
    p.add_argument("--top", type=int, default=32)
    p.add_argument("--draws", type=int, default=64)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    assert args.top > 0 and args.draws > 0
    torch.set_num_threads(1)
    with torch.inference_mode():
        for i in args.layers:
            run(args, i)

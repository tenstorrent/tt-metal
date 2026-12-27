# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate QK alignment and P,V precision on fixed 1024-token histories.

The HiFi4 alignment model is a hypothesis. It omits the device's
normalization/projection errors, SFPU exp and approximate prompt reductions.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.autoports.nemotron_cascade.reference.face_alignment import errors, exponent, truncate
from models.autoports.nemotron_cascade.tt.attention_alignment import grid
from models.autoports.nemotron_cascade.tt.max_attention import load, weights


def matmul(a, b):
    """Estimate error of a @ b.T in 16xN blocks to bound scratch RAM."""
    wm = b.reshape(len(b), -1, 8)
    ew = exponent(wm)
    wh = truncate(wm, ew, 4)
    parts = ew, wh, wm - wh
    return torch.cat([errors(q.reshape(len(q), -1, 8), parts).sum(0) for q in a.split(16)])


def qk(q, k, aligned):
    score = torch.einsum("pghd,gtd->pght", q, k)
    if aligned:
        for group in (0, 1):
            rows = q[:, group].reshape(-1, 128)
            score[:, group] += matmul(rows, k[group]).view(len(q), 16, -1)
    return score


def probabilities(logits, mask, bits, rounding, pre_scaled=False):
    # At <=1024 tokens all 128-key pages occupy distinct online lanes.
    # The numerator matmul sees each exponential before renormalization.
    scale = 1 if pre_scaled else 128**-0.5
    scores = logits.masked_fill(mask, -torch.inf).unflatten(-1, (-1, 128))
    maxima = scores.amax(-1, keepdim=True).clamp_min(-1e20)
    numer = ((scores - maxima) * scale).exp()
    factors = ((maxima - maxima.amax(-2, keepdim=True)) * scale).exp()
    total = (factors * numer).sum((-2, -1), keepdim=True)
    if bits:
        q = torch.exp2((exponent(numer) - bits).float().clamp_min(-126))
        numer = (numer / q).round() * q if rounding else (numer / q).trunc() * q
    return (numer * factors / total).flatten(-2)


def run(a, index):
    prior = load(a.history / (f"residual-{index-1}.pt" if a.from_tail else f"{index-1}.pt"))[-1024:]
    assert prior.shape == (1024, 2688)
    positions = torch.tensor(a.positions)
    x = prior[positions].float()
    gain, qw, kw, vw, ow = weights(a.weights, index)
    norm = F.rms_norm(prior.float(), (2688,), gain, 1e-5)
    q = F.linear(norm[positions], qw).reshape(len(x), 2, 16, 128)
    k, v = [F.linear(norm, w).view(len(prior), 2, 128).transpose(0, 1) for w in (kw, vw)]
    mask = torch.arange(len(prior))[None, None, None] > positions[:, None, None, None]
    ideal = qk(q, k, False)
    base = ideal.masked_fill(mask, -torch.inf)
    truth = (base * (128**-0.5)).softmax(-1)
    torch.testing.assert_close(probabilities(ideal * (128**-0.5), mask, 0, False, True), truth, atol=5e-6, rtol=1e-5)
    shifted = ((base - base.amax(-1, keepdim=True)) * (128**-0.5)).softmax(-1)
    torch.testing.assert_close(probabilities(ideal, mask, 0, False), shifted, atol=5e-6, rtol=1e-5)
    # The two orderings can differ measurably when scores are large.
    # Keep the original strict cross-order comparison after diagnostics.
    d = (shifted - truth).abs()
    pos = torch.unravel_index(d.argmax(), d.shape)
    print("ordering", index, float(d.max()), float(ideal[pos]), float(ideal.abs().max()), flush=True)
    target = torch.einsum("pght,gtd->pghd", truth, v).flatten(1)
    update = F.linear(target, ow)
    post = x + update
    rounded_v = v.bfloat16().float()
    out = {}

    def case(name, logits, values, pbits=0, nearest=False):
        p = probabilities(logits, mask, pbits, nearest)
        mixed = torch.einsum("pght,gtd->pghd", p, values).flatten(1)
        delta = F.linear(mixed - target, ow)
        out[name] = [
            float((delta.norm(dim=1) / update.norm(dim=1)).mean()),
            float((delta.norm(dim=1) / post.norm(dim=1)).mean()),
            float((mixed - target).norm() / target.norm()),
            float(delta.norm() / post.norm()),
            float(((logits - ideal) * truth).abs().sum(-1).mean() * (128**-0.5)),
        ]

    case("shift only", ideal, v)
    case("V only", ideal, rounded_v)
    case("P only", ideal, v, 10)
    case("P nearest", ideal, v, 10, True)
    case("P 7b", ideal, v, 7)
    case("PV", ideal, rounded_v, 10)
    print("Storage", index, out, flush=True)
    grids = (
        [(0, 0), (3, 0), (4, 0), (3, 3), (2, 0), (5, 0), (4, 4), (0, 3)]
        if a.all_terms
        else [(0, 0), (3, 0), (0, 3), (5, 0), (0, 5), (3, 3)]
    )
    if a.third_query:
        grids = [(0, 0), (4, 4), (3, 0), (4, 0), (5, 5), (4, 5), (3, 5)]
    for bq, bk in grids:
        qh, ql = grid(q, bq, 8)
        kh, kl = grid(k, bk, 8)
        raw = qk(qh, kh, False)
        modeled = qk(qh, kh, True)
        low_q = qk(ql, kh, a.all_terms)
        low = low_q + qk(qh, kl, a.all_terms)
        second = qk(ql, kl, a.all_terms)
        tag = f"q{bq}k{bk}"
        case(tag, modeled + low, v)
        case(tag + " all terms", modeled + low + second, v)
        case(tag + " second PV", modeled + low + second, rounded_v, 10)
        case(tag + " PV", modeled + low, rounded_v, 10)
        if a.third_query and bq and bk:
            rounded = (qh + ql).bfloat16().float()
            three = modeled + low_q + qk(rounded, kl, a.all_terms)
            case(tag + " compensated", three, v)
            case(tag + " compensated PV", three, rounded_v, 10)
        if not (bq or bk):
            case("split rounding", raw + qk(ql, kh, False) + qk(qh, kl, False), v)
            case("QK only", modeled + low, v)
            case("QK P", modeled + low, v, 10)
            case("QK V", modeled + low, rounded_v)
            case("QK PV", modeled + low, rounded_v, 10)
            case("QK PV nearest", modeled + low, rounded_v, 10, True)
        print("QK", index, tag, out[tag], flush=True)
    print(json.dumps(dict(index=index, results=out)), flush=True)
    torch.testing.assert_close(probabilities(ideal, mask, 0, False), truth, atol=5e-6, rtol=1e-5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[12, 19])
    p.add_argument(
        "--positions", nargs="+", type=int, default=[784, 785, 787, 807, 808, 883, 538, 536, 564, 561, 556, 811]
    )
    p.add_argument("--all-terms", action="store_true")
    p.add_argument("--third-query", action="store_true")
    p.add_argument("--from-tail", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for layer in args.layers:
            run(args, layer)

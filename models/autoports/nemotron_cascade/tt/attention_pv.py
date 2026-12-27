# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate TF32 probability rounding and P @ V alignment with fixed incoming activations."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from models.autoports.nemotron_cascade.tt.attention_alignment import grid
from models.autoports.nemotron_cascade.tt.attention_probabilities import matmul, qk
from models.autoports.nemotron_cascade.tt.max_attention import load, weights


def run(history, weights_dir, index, planes=None):
    suffix = planes == "suffix"
    length = 16384 if suffix else 1024
    x = load(history / f"residual-{index-1}.pt")[-length:].float()
    assert x.shape == (length, 2688)
    pos = (
        torch.tensor([15999, 16383])
        if suffix
        else torch.tensor([43, 128, 213, 299, 384, 469, 555, 640, 725, 811, 896, 981])
    )
    g, qw, kw, vw, ow = weights(weights_dir, index)
    z = F.rms_norm(x, (2688,), g, 1e-5)
    query = F.linear(z[pos], qw).reshape(len(pos), 2, 16, 128)
    k, v = [F.linear(z, w).view(length, 2, 128).transpose(0, 1) for w in (kw, vw)]
    mask = torch.arange(length)[None, None, None] > pos[:, None, None, None]
    score = qk(query, k, False)
    truth = (score.masked_fill(mask, -torch.inf) * (128**-0.5)).softmax(-1)
    update = F.linear(torch.einsum("pght,gtd->pghd", truth, v).flatten(1), ow)
    post = x[pos] + update

    def measure(name, mixed):
        err = F.linear(mixed.flatten(1), ow) - update
        if suffix:
            for i in range(len(pos)):
                print(
                    index,
                    name,
                    int(pos[i]),
                    *(float(err[i].norm() / ref[i].norm()) for ref in (update, post)),
                    flush=True,
                )
        print(index, name, *(float(err.norm() / ref.norm()) for ref in (update, post)), flush=True)

    qh, ql = grid(query, 4, 8)
    kh, kl = grid(k, 5, 8)
    high = v.bfloat16().float()
    low = (v - high).bfloat16().float()
    actual = sum(qk(a, b, True) for a in (qh, ql) for b in (kh, kl))
    page = actual.masked_fill(mask, -torch.inf).unflatten(-1, (-1, 128))
    peak = page.amax(-1, keepdim=True).clamp_min(-1e20)
    if suffix:
        # Position 15999 ends an aligned 128-token wave. Position
        # 16383 is the last decode row. Each logical stripe maintains
        # its own running maximum, with an independent final merge.
        for i, lanes in enumerate((12, 96)):
            for lane in range(lanes):
                stripe = peak[i, ..., lane::lanes, :]
                stripe.copy_(stripe.cummax(dim=-2).values)
    if planes == "fixed":
        # A constant grid depends on the exponent of each page relative to the
        # online maximum. Model a single worker traversing adjacent pages.
        peak = peak.cummax(dim=-2).values
    p = ((page - peak) * (128**-0.5)).exp()
    factor = ((peak - peak.amax(-2, keepdim=True)) * (128**-0.5)).exp()
    exact = (factor * p).sum((-1, -2)).unsqueeze(-1)
    print(index, "score", float(((actual - score) * truth).abs().sum(-1).mean()), flush=True)

    def corrected(numerator, terms):
        aligned = numerator.clone()
        for j in range(2):
            for block in range(length // 128):
                part = 0
                for prob, value in terms:
                    matrix = prob[:, j, :, block].reshape(-1, 128)
                    value_part = value[j, block * 128 : (block + 1) * 128].T.contiguous()
                    part = part + matmul(matrix, value_part)
                aligned[:, j] += factor[:, j, :, block] * part.view(len(pos), 16, 128)
        return aligned

    if planes:
        if suffix:
            a = (p.view(torch.int32) & -8192).view(torch.float32)
            num = torch.einsum("pght,gtd->pghd", (factor * a).flatten(-2), high + low)
            measure("unpaired", corrected(num, ((a, high), (a, low))) / exact)
            ideal = torch.einsum("pght,gtd->pghd", (factor * p).flatten(-2), high + low)
            measure("ideal_pv", ideal / exact)
        tests = {
            "suffix": ((3, 8, 4), (4, 16, 4), (5, 0, 4)),
            "products": ((3, 8, 4), (3, 16, 4), (3, 32, 4), (3, 128, 4), (4, 16, 4), (3, 8, 3), (3, 16, 3)),
            "columns": ((2, 1, 4), (3, 1, 4), (4, 1, 4), (5, 1, 4), (3, 2, 4), (4, 2, 4), (5, 2, 4)),
            "fixed": ((3, 8, 4), (4, 16, 4), (3, 0, 4), (4, 0, 4), (5, 0, 4), (6, 0, 4), (7, 0, 4)),
        }
        for bits, width, count in tests[planes]:
            if width:
                ph, pl = grid(p, bits, width)
            else:
                ph = ((p * (2**bits)).round() * (2**-bits)).bfloat16().float()
                pl = (p - ph).bfloat16().float()
            numerator = torch.einsum("pght,gtd->pghd", (factor * (ph + pl)).flatten(-2), high + low)
            if count == 3:
                numerator -= torch.einsum("pght,gtd->pghd", (factor * pl).flatten(-2), low)
            terms = ((ph, high), (pl, high), (ph, low), (pl, low))[:count]
            measure(f"P{bits}K{width}_{count}", corrected(numerator, terms) / exact)
        return

    for label, a in (
        ("float", p),
        ("trunc", (p.view(torch.int32) & -8192).view(torch.float32)),
        ("nearest", ((p.view(torch.int32) + 4096) & -8192).view(torch.float32)),
    ):
        den = (factor * a).sum((-1, -2)).unsqueeze(-1)
        numerator = torch.einsum("pght,gtd->pghd", (factor * a).flatten(-2), high + low)
        measure(label + "_exact", numerator / exact)
        measure(label + "_matched", numerator / den)
        aligned = corrected(numerator, ((a, high), (a, low)))
        measure(label + "_fpu", aligned / exact)
        measure(label + "_fpu_matched", aligned / den)

    for bits, grid_by in ((3, "P"), (4, "P"), (3, "V"), (4, "V"), (3, "VK8")):
        ph, pl = (p, torch.zeros_like(p)) if grid_by != "P" else grid(p, bits, 8)
        vh, vl = high, low
        a = ph + pl
        if grid_by != "P":
            vh, vl = [
                b.transpose(-1, -2) for b in grid(v.transpose(-1, -2).contiguous(), bits, 1 if grid_by == "V" else 8)
            ]
            a = ((p.view(torch.int32) + 4096) & -8192).view(torch.float32)
            ph = a
        den = (factor * a).sum((-1, -2)).unsqueeze(-1)
        numerator = torch.einsum("pght,gtd->pghd", (factor * a).flatten(-2), vh + vl)
        terms = ((ph, vh), (pl, vh), (a, vl)) if grid_by == "P" else ((ph, vh), (a, vl))
        measure(grid_by + str(bits) + "_split", corrected(numerator, terms) / den)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("history", type=Path)
    p.add_argument("weights_dir", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[12, 19])
    p.add_argument(
        "--planes",
        choices=("products", "columns", "fixed", "suffix"),
        help="Compare P groups at a fixed original denominator",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for i in args.layers:
            run(args.history, args.weights_dir, i, args.planes)

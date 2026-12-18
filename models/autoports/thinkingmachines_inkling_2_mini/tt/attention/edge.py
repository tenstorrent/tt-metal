# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FP32 one-query attention at the final supported position, with a repeated read-only page."""

import math

import torch

PAGES = 8192
POSITION = PAGES * 128 - 1
ROW = 255


def page_table(ids):
    """Keep the first physical page read-only and reserve a unique final page."""
    table = ids[:, :1].expand(-1, PAGES).clone()
    table[:, -1] = ids[:, 1]
    return table


def reference(g, weights, full, pages=PAGES):
    """Physical page zero is repeated pages-1 times, followed by page one."""
    if pages < 10:
        raise ValueError(pages)
    result = dict(g)
    for key in ("q", "rel", "context"):
        result[key] = g[key].clone()
    if full:
        tau = 1 + 0.1 * math.log(max(1.0, pages * 128 / 8192))
        result["q"][ROW] *= tau
        result["rel"][ROW] *= tau

    # Nine repeats and a tail exactly preserve the most recent 1024 rows.
    # Only the first copy collapses additional pages without relative bias.
    rows = torch.cat([torch.arange(128).repeat(9), torch.arange(128, 256)])
    if not full:
        rows = rows[-1024:]
    k, v = (g[key][rows].repeat_interleave(3, 1) for key in ("k", "v"))
    scores = (k * result["q"][ROW]).sum(-1) * (128**-0.5)
    if full:
        scores[:128] += math.log(pages - 9)
    bias = result["rel"][ROW] @ weights["attn.rel_logits_proj.proj"]
    scores[-1024:] += bias.flip(-1).T
    prob = torch.cat((scores, g["sink"][ROW : ROW + 1])).T.contiguous().softmax(-1).T[:-1]
    result["context"][ROW] = (v * prob[..., None]).sum(0)
    return result

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""FP32 one-query attention at the final supported position, with a repeated read-only page."""

import math

import torch

PAGES = 8192
POSITION = PAGES * 128 - 1
ROW = 255


def page_table(ids, tail_pages=1, *, pages=PAGES):
    """Keep the first physical page read-only and reserve unique final pages."""
    if not 10 <= pages <= PAGES or pages <= tail_pages:
        raise ValueError((pages, tail_pages))
    table = ids[:, :1].expand(-1, (pages + 7) // 8 * 8).clone()
    if not 1 <= tail_pages < ids.shape[-1]:
        raise ValueError(tail_pages)
    table[:, pages - tail_pages : pages] = ids[:, 1 : 1 + tail_pages]
    return table


def physical_table(ids, count, tail_pages=1):
    """Unique KV page IDs for the same contents as page_table, retaining the raw history addresses."""
    if ids.shape[0] != 1 or int(ids.min()) < 0 or int(ids.max()) >= count:
        raise ValueError((ids.shape, count))
    table = page_table(ids, tail_pages)
    added = PAGES - 1 - tail_pages
    table[0, :added] = torch.arange(count, count + added, dtype=table.dtype)
    if table.unique().numel() != PAGES:
        raise ValueError("Expected distinct physical pages")
    return table, count + added


def reference(g, weights, full, pages=PAGES, *, row=ROW):
    """Physical page zero is repeated pages-1 times, followed by page one."""
    if pages < 10:
        raise ValueError(pages)
    if row < 128 or row >= 256:
        raise ValueError(row)
    result = dict(g)
    for key in ("q", "rel", "context"):
        result[key] = g[key].clone()
    if full:
        tau = 1 + 0.1 * math.log(max(1.0, ((pages - 1) * 128 + row % 128 + 1) / 8192))
        result["q"][row] *= tau
        result["rel"][row] *= tau

    # Nine repeats and a tail exactly preserve the most recent 1024 rows.
    # Only the first copy collapses additional pages without relative bias.
    rows = torch.cat([torch.arange(128).repeat(9), torch.arange(128, row + 1)])
    if not full:
        rows = rows[-1024:]
    k, v = (g[key][rows].repeat_interleave(3, 1) for key in ("k", "v"))
    scores = (k * result["q"][row]).sum(-1) * (128**-0.5)
    if full:
        scores[:128] += math.log(pages - 9)
    bias = result["rel"][row] @ weights["attn.rel_logits_proj.proj"]
    scores[-1024:] += bias.flip(-1).T
    prob = torch.cat((scores, g["sink"][row : row + 1])).T.contiguous().softmax(-1).T[:-1]
    result["context"][row] = (v * prob[..., None]).sum(0)
    return result


def suffix_reference(g, weights, valid, pages=PAGES):
    """Global attention ending on a page boundary after an aliased read-only prefix.

    Physical inputs span the prefix's last 128 rows and all suffix queries.
    Fold duplicate keys beyond the 1024-entry bias range into a log weight.
    """
    prefix = pages - valid // 128
    if valid % 128 or prefix < 9 or valid < 128 or 128 + valid > min(8192, len(g["q"])):
        raise ValueError((valid, pages))
    result = dict(g)
    for key in ("q", "rel", "context"):
        result[key] = g[key].clone()
    suffix = slice(128, 128 + valid)
    absolute = torch.arange(prefix * 128 + 1, pages * 128 + 1, dtype=torch.float32)
    tau = 1 + 0.1 * (absolute / 8192).clamp_min(1).log()
    result["q"][suffix] *= tau[:, None, None]
    result["rel"][suffix] *= tau[:, None, None]
    rows = torch.cat([torch.arange(128).repeat(9), torch.arange(128, 128 + valid)])
    k, v = (g[key][rows].transpose(0, 1).repeat_interleave(3, 0) for key in ("k", "v"))
    for start in range(0, valid, 32):
        block = slice(128 + start, 128 + start + 32)
        q = result["q"][block].transpose(0, 1)
        scores = (q @ k.transpose(-2, -1)) * 128**-0.5
        scores[:, :, :128] += math.log(prefix - 8)
        distance = 9 * 128 + start + torch.arange(32)[:, None] - torch.arange(len(rows))
        profiles = (result["rel"][block] @ weights["attn.rel_logits_proj.proj"]).transpose(0, 1)
        bias = profiles.gather(-1, distance.clamp(0, 1023).expand(len(q), -1, -1))
        scores += bias.masked_fill(distance >= 1024, 0).masked_fill(distance < 0, -torch.inf)
        logits = torch.cat((scores, g["sink"][block].T.unsqueeze(-1)), dim=-1)
        result["context"][block] = (logits.softmax(-1)[..., :-1] @ v).transpose(0, 1)
    return result

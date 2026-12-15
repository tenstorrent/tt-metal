# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the tp ranks of the draft on ONE chip, in lockstep (G-E1 on a single chip, DFLASH2_PLAN.md W3: "1 x 1 chip 30 min").

A mesh run gives every chip one ``DraftTT`` and satisfies the all-reduce yields of ``block_steps`` with ``ttnn.all_reduce``; here the tp ranks' ``DraftTT`` objects live on the SAME
device (each its own weights shard, ring and codebook shard) and ``run_lockstep`` answers every yield with the sum of the ranks' partials (sequential bf16 adds: the pessimistic ring-reduce
model of ``mirror.allreduce``). ``selector_lockstep`` is the tp selector of phase 1: per-rank top-16 over the rank's vocab shard on the device, the 4 x 16 candidates merged on the host
by (value desc, id asc) (the production tie rule; a fused two-stage top-k replaces it), then per-rank masked codebook gathers summed on the device and the same batched edge matmul + single-core walk."""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DRAM, RM


def run_lockstep(ranks, ids, T):
    """HID [1,1,32,hidden] of the block, computed by all ranks in lockstep (rank 0's copy returned; every rank holds the same values)."""
    gens = [r.block_steps(ids, T) for r in ranks]
    parts = [next(g) for g in gens]
    while True:
        red = parts[0]
        for p in parts[1:]:
            red = ttnn.add(red, p, memory_config=DRAM)
        nxt, done = [], []
        for g in gens:
            try:
                nxt.append(g.send(red))
            except StopIteration as e:
                done.append(e.value)
        if done:
            assert len(done) == len(gens), "ranks yielded a different number of all-reduces"
            return done[0]
        parts = nxt


def selector_lockstep(ranks, hid, anchors, k, read=True):
    """proposals torch [B, k] from HID with the tp ranks' vocab shards (see the module docstring); ``read=False``: the device words [1, 1, 1, 32] of the walk instead."""
    r0 = ranks[0]
    cfg, B = r0.cfg, r0.lanes
    rows = r0.select_rows(hid, k)
    n = B * k
    vals_all, ids_all = [], []
    for r in ranks:
        v, i = ttnn.topk(r.mm(rows, r.head), k=cfg.topk, dim=-1, largest=True, sorted=True)
        vals_all.append(ttnn.to_torch(v).reshape(n, cfg.topk).float())
        ids_all.append(ttnn.to_torch(i).reshape(n, cfg.topk).to(torch.int64) + r.s.vocab_lo)
    vals, ids = torch.cat(vals_all, 1), torch.cat(ids_all, 1)  # [n, tp * 16]
    cand = torch.zeros(n, cfg.topk, dtype=torch.int64)
    val = torch.zeros(n, cfg.topk)
    for row in range(n):
        order = sorted(range(vals.shape[1]), key=lambda j: (-float(vals[row, j]), int(ids[row, j])))[: cfg.topk]
        cand[row], val[row] = ids[row, order], vals[row, order]
    dev = r0.dev
    cand_t = ttnn.from_torch(cand.to(torch.int32), dtype=ttnn.uint32, layout=RM, device=dev, memory_config=DRAM)
    vals_t = r0.up(val.reshape(1, 1, n, cfg.topk).to(torch.bfloat16))
    pred = torch.cat(
        [torch.as_tensor(anchors).reshape(B, 1, 1).expand(B, 1, cfg.topk), cand.view(B, k, cfg.topk)[:, :-1]], 1
    ).reshape(n, cfg.topk)

    def gathered(table_of, ids_):
        acc = None
        for r in ranks:  # each rank's shard answers the ids it owns, the others hit its zero row (index vocab_per)
            lo, per = r.s.vocab_lo, r.s.vocab_per
            local = torch.where((ids_ >= lo) & (ids_ < lo + per), ids_ - lo, torch.full_like(ids_, per))
            g = r._gather(table_of(r), local)
            acc = g if acc is None else ttnn.add(acc, g, memory_config=DRAM)
        return acc

    pc, sc = gathered(lambda r: r.pred_cb, pred), gathered(lambda r: r.succ_cb, cand)
    return r0.finish_proposals(rows, vals_t, cand_t, anchors, k, pc_sc=(pc, sc), read=read)

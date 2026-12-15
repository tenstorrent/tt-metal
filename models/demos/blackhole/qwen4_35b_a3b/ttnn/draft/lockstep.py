# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-E: the tp ranks of the draft on ONE chip, in lockstep (G-E1 on a single chip, DFLASH2_PLAN.md W3: "1 x 1 chip 30 min").

A mesh run gives every chip one ``DraftTT`` and satisfies the all-reduce yields of ``block_steps`` with ``ttnn.all_reduce``; here the tp ranks' ``DraftTT`` objects live on the SAME
device (each its own weights shard, ring and codebook shard) and ``run_lockstep`` answers every yield with the sum of the ranks' partials (sequential bf16 adds: the pessimistic ring-reduce
model of ``mirror.allreduce``). ``selector_lockstep`` is the tp selector of phase 1: per-rank top-16 over the rank's vocab shard on the device, the 4 x 16 candidates merged on the host
by (value desc, id asc) (the production tie rule; a fused two-stage top-k replaces it), then per-rank masked codebook gathers summed on the device and the same batched edge matmul + single-core walk."""

from __future__ import annotations

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2 import DRAM, RM


def sum_parts(parts):
    """The lockstep all-reduce: sequential bf16 adds of the ranks' partials (the pessimistic ring-reduce model of ``mirror.allreduce``)."""
    red = parts[0]
    for p in parts[1:]:
        red = ttnn.add(red, p, memory_config=DRAM)
    return red


def run_lockstep(ranks, ids, T, reduce=sum_parts):
    """HID [1,1,32,hidden] of the block, computed by all ranks in lockstep (rank 0's copy returned; every rank holds the same values). ``reduce(parts)``: the all-reduce of the ranks' partials (a mesh drafter: one SPMD
    rank, ``ttnn.all_reduce`` of its partial)."""
    gens = [r.block_steps(ids, T) for r in ranks]
    parts = [next(g) for g in gens]
    while True:
        red = reduce(parts)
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


def merge_candidates(vals, ids, topk):
    """The host merge of the tp ranks' top-k: vals / ids [n, tp * topk] (float / int64, global ids) -> (cand [n, topk] int64, val [n, topk] float) ordered by (value desc, id asc), the production tie rule."""
    v, i = torch.as_tensor(vals).float().numpy(), torch.as_tensor(ids).to(torch.int64).numpy()
    order = np.lexsort((i, -v), axis=-1)[:, :topk]  # primary key last: value descending, then id ascending
    return (
        torch.from_numpy(np.take_along_axis(i, order, 1)),
        torch.from_numpy(np.take_along_axis(v, order, 1)),
    )


def pred_ids(anchors, cand, B, k, topk):
    """[B * k, topk] predecessor ids of the codebook lookups: slot 0 = the anchor, slot j = the candidates of slot j - 1."""
    return torch.cat(
        [torch.as_tensor(anchors).reshape(B, 1, 1).expand(B, 1, topk), cand.view(B, k, topk)[:, :-1]], 1
    ).reshape(B * k, topk)


def local_ids(ids, lo, per):
    """The row each rank's codebook shard (rows lo .. lo + per, then a zero row at index ``per``) answers for ``ids``: the local row of an id it owns, the zero row otherwise."""
    return torch.where((ids >= lo) & (ids < lo + per), ids - lo, torch.full_like(ids, per))


def selector_lockstep(ranks, hid, anchors, k, read=True, rows=None):
    """proposals torch [B, k] from HID with the tp ranks' vocab shards (see the module docstring); ``read=False``: the device words [1, 1, 1, 32] of the walk instead; ``rows``: the selected rows [1, 1, B k, hidden]
    when the caller already has them (the mesh drafter's persistent ``rows[k]``: ``hid`` is then unused)."""
    r0 = ranks[0]
    cfg, B = r0.cfg, r0.lanes
    if rows is None:
        rows = r0.select_rows(hid, k)
    n = B * k
    vals_all, ids_all = [], []
    for r in ranks:
        v, i = ttnn.topk(r.mm(rows, r.head), k=cfg.topk, dim=-1, largest=True, sorted=True)
        vals_all.append(r.place.read(v).reshape(n, cfg.topk).float())
        ids_all.append(r.place.read(i).reshape(n, cfg.topk).to(torch.int64) + r.s.vocab_lo)
    cand, val = merge_candidates(torch.cat(vals_all, 1), torch.cat(ids_all, 1), cfg.topk)
    cand_t = r0.place.put(cand.to(torch.int32), ttnn.uint32, RM)
    vals_t = r0.up(val.reshape(1, 1, n, cfg.topk).to(torch.bfloat16))
    pred = pred_ids(anchors, cand, B, k, cfg.topk)

    def gathered(table_of, ids_):
        acc = None
        for r in ranks:  # each rank's shard answers the ids it owns, the others hit its zero row (index vocab_per)
            g = r._gather(table_of(r), local_ids(ids_, r.s.vocab_lo, r.s.vocab_per))
            acc = g if acc is None else ttnn.add(acc, g, memory_config=DRAM)
        return acc

    pc, sc = gathered(lambda r: r.pred_cb, pred), gathered(lambda r: r.succ_cb, cand)
    return r0.finish_proposals(rows, vals_t, cand_t, anchors, k, pc_sc=(pc, sc), read=read)


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])


class Compare:
    """A rank set vs a REFERENCE rank set (``DraftFused`` both, the same chip) fed the same rows: the silicon numerics gate of a changed config (draft_ge1 --fused / --ref, ke_ge3b_window.sh; host check tests/numerics_ref_sim.py).
    ``block`` runs both in lockstep and records, per round, the PCC / relative L2 error of every layer's residual stream output (rank 0 of each set: the residual is replicated after each all-reduce) and of the final hidden;
    ``summary`` = the per-layer min / mean PCC, max relative error, final PCC and the gate verdict. Rings / appends are the caller's (both sets get the same ``load_ring`` / ``append``).
    """

    def __init__(self, ranks, refs):
        self.ranks, self.refs = ranks, refs
        self._cap = dict(dev=[], ref=[])
        n, h = ranks[0].n, ranks[0].cfg.hidden
        for tag, rk in (("dev", ranks[0]), ("ref", refs[0])):
            rk.dbg = lambda l, r, tag=tag, rd=rk.place.read: self._cap[tag].append(rd(r).reshape(n, h).float())
        self.layer_pcc, self.layer_rel, self.final_pcc = [], [], []

    def block(self, ids, T):
        """(HID, HID_ref) of the block of both sets (device tensors)."""
        hid, hid_r = run_lockstep(self.ranks, ids, T), run_lockstep(self.refs, ids, T)
        a, b = self._cap["dev"], self._cap["ref"]
        assert len(a) == len(b) == self.ranks[0].run_layers, (len(a), len(b))
        self.layer_pcc.append([_pcc(x, y) for x, y in zip(a, b)])
        self.layer_rel.append([float((x - y).norm() / y.norm()) for x, y in zip(a, b)])
        self.final_pcc.append(_pcc(self.ranks[0].place.read(hid).float(), self.refs[0].place.read(hid_r).float()))
        a.clear(), b.clear()
        return hid, hid_r

    def summary(self, gate_layer=0.995, gate_final=0.998):
        lp = torch.tensor(self.layer_pcc)  # [rounds, layers]
        out = dict(
            rounds=len(self.layer_pcc),
            layer_pcc_min=lp.min(0).values.tolist(),
            layer_pcc_mean=lp.mean(0).tolist(),
            layer_relerr_max=torch.tensor(self.layer_rel).max(0).values.tolist(),
            final_pcc_min=min(self.final_pcc),
            final_pcc_mean=sum(self.final_pcc) / len(self.final_pcc),
        )
        out["ok"] = bool(float(lp.min()) >= gate_layer and out["final_pcc_min"] >= gate_final)
        return out

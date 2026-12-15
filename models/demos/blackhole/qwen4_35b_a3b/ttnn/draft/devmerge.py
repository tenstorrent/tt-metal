# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-738 (2b): the DEVICE MERGE of the mesh drafter: the tp per-chip top-16 lists -> the merged top-16 + everything trace B reads, without the host round trip (read of ~7 KB, ``merge_candidates``, 3 uploads: ~1.25 ms of the 5.02 ms
D, G-E4 17:50Z [E]).

The exact host rule is (value DESC, global id ASC) over the tp * 16 candidates (``lockstep.merge_candidates``). Ids: a chip's LOCAL id is < 62080 (fits the uint16 of its top-k), the GLOBAL id (chip * 62080 + local) is < 248320 = 18 bits:
it is carried in fp32 (exact below 2^24) and NEVER through a 16-bit dtype (the first version put it in a 16-bit key field: silicon ``check`` 19:08Z, ids > 65535 saturated to 65535; the ttsim gate of that version used a quarter-size shard, so
it could not see it). Values are bf16: exact in fp32 and in the bf16 ``vals`` tensor. The tie rule is exact in two steps over the gathered tp * 16 candidates:

    1. SORT BY GLOBAL ID (ascending): ``ttnn.topk(k = tp * 16)`` of the key ``vocab - 1 - gid`` (distinct exact fp32 integers); its POSITIONS ``gather`` the values (and its keys give the ids back).
    2. TOP-16 BY VALUE with the position as the tie field: key = the value's fp32 bits | a 6-bit field (63 - pos for value >= 0, pos for value < 0: a lower position = a larger key), one ``ttnn.topk``; keys are distinct so no
       tie rule of the top-k is involved, and its POSITIONS ``gather`` the merged values / global ids. Equal values therefore keep ascending global id.

so the result is the host rule whatever order each chip's own (unstable) top-k returned its ties in. Silicon history: the first version's key carried the id in a 16-bit field (fail above); its value path (all_gather fp32 RM, fp32 top-k,
bitcast / bitwise ops) was bit-correct on silicon (``check`` 19:08Z: only the id lanes differed). This version uses those op classes + ``ttnn.gather`` (paged_kv / qsa_prefill use it on silicon), no ``stable`` / payload top-k.

Per round, on EVERY chip (SPMD, identical results, ~50 small ops on 1-2 tiles):

    pack       (per chip)  value bf16 -> fp32;  gid = local id + chip * per (fp32);  fp32 ROW_MAJOR [1, 1, n, 32] = [values 16 | gids 16]
    all_gather (dim 3)     [1, 1, n, 32 tp]  -- the ONE collective (the model's own ``candidate_gather`` call and dtype / layout: fp32 ROW_MAJOR [1,1,32,16] -> dim 3, cluster axis 1, ring)
    finish     split chip-major blocks -> values [n, tp * 16] / gids; the two steps above; merged vals (bf16 TILE) / cand (uint32 RM, global ids);
               pred ids = (the lane's anchor, then the candidates of slot j - 1) -- ``lockstep.pred_ids`` -- and the codebook-shard rows of the pred ids and of the candidates (``lockstep.local_ids``: the local row of an id the
               chip owns, the zero row ``per`` otherwise), written into the persistent tensors trace B reads.

``gather`` is the seam: ``ttnn.all_gather`` on the mesh; the ttsim stand-in (``tests/device_merge_sim.py``: one device, tp view ranks) concatenates the chips' pack tensors on dim 3 -- the same layout. Everything the traces hold across a replay is
allocated in ``__init__`` (before any capture); ``finish`` / ``pack`` only write into those (``ttnn.copy``) -- the TraceStage rule.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import PerRank

FP32, BF16, U32, U16 = ttnn.float32, ttnn.bfloat16, ttnn.uint32, ttnn.uint16
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG


class DeviceMerge:
    """One K of one rank: ``place`` = ``Mesh`` (the SPMD rank: per-chip constants through ``PerRank``) or a ``ViewRank`` (the ttsim stand-in of chip r). ``outs`` = the persistent ``cand`` [n, 16] uint32 RM, ``vals`` [1, 1, n, 16]
    bf16 TILE, ``pidx`` / ``sidx`` [n, 16] uint32 RM tensors of this rank that trace B reads (written in place). ``shared=False``: this rank's ``cand`` / ``vals`` are written by another rank (the view stand-in: all views share them).
    """

    sort_by_id = True  # step 1 of the tie rule (the ttsim gate flips it: a mutant that must FAIL)

    def __init__(self, place, tp: int, per: int, B: int, k: int, outs: dict, *, topk: int = 16, shared: bool = True):
        if per > 65535 or tp * per >= 1 << 24:
            raise ValueError(
                f"per-chip shard {per} (tp {tp}): local ids must fit the uint16 of a chip's top-k and global ids fp32"
            )
        self.place, self.tp, self.per, self.B, self.k, self.tk, self.shared = place, tp, per, B, k, topk, shared
        self.n = n = B * k
        self.cand, self.vals, self.pidx, self.sidx = outs["cand"], outs["vals"], outs["pidx"], outs["sidx"]
        off = lambda rows: PerRank(  # noqa: E731  the chip's first global id, per device
            [torch.full((1, 1, rows, topk), float(c * per)) for c in range(tp)]
        )
        self.base = place.put(off(n), FP32, TILE)  # global id = local id + base
        self.lo = place.put(off(2 * n), FP32, TILE)  # ids -> this chip's local rows: id - lo
        self.perc = place.put(
            torch.full((1, 1, 2 * n, topk), float(per)), FP32, TILE
        )  # the zero row of the codebook shard
        self.iota = place.put(
            torch.arange(tp * topk, dtype=torch.float32).expand(1, 1, n, tp * topk).contiguous(), FP32, TILE
        )  # the candidate positions 0 .. tp * 16 - 1
        self.gid_top = float(tp * per - 1)  # the sort key of step 1 = gid_top - gid >= 0
        self.anc = place.put(
            torch.zeros(B, 1, topk, dtype=torch.int32), U32, RM
        )  # the lanes' anchors (host-written per round, ``set_anchors``)

    # ---------------------------------------------------------------------------------------------------------------------- host seam
    def set_anchors(self, anchors):
        """The round's anchor tokens (host) -> the persistent ``anc`` [B, 1, 16] (the predecessor ids of slot 0), in place, before trace A / B."""
        x = torch.as_tensor(anchors).to(torch.int32).reshape(self.B, 1, 1).expand(self.B, 1, self.tk).contiguous()
        self.place.refill(self.anc, x, U32, RM)

    # ---------------------------------------------------------------------------------------------------------------------- device part
    @staticmethod
    def _u32(f):
        """fp32 integers (exact below 2^24) -> uint32. The ONLY id dtype change: never through a 16-bit type."""
        return ttnn.typecast(f, U32)

    def pack(self, v, ix):
        """This chip's top-16 (``v`` bf16 TILE [1, 1, n, 16], ``ix`` uint16 TILE LOCAL ids < 62080) -> fp32 ROW_MAJOR [1, 1, n, 32] = [values | global ids]."""
        gid = ttnn.add(ttnn.typecast(ix, FP32), self.base)  # global id = local + chip * per < 248320, exact in fp32
        return ttnn.to_layout(ttnn.concat([ttnn.typecast(v, FP32), gid], dim=3), RM)

    def finish(self, gathered):
        """``gathered`` fp32 RM [1, 1, n, tp * 32] (every chip's pack, chip-major) -> the merged results written into ``vals`` / ``cand`` / ``pidx`` / ``sidx``. Returns nothing (trace outputs are the persistent tensors)."""
        n, tk, B, k, tp = self.n, self.tk, self.B, self.k, self.tp
        w = tp * tk
        blocks = ttnn.reshape(gathered, (n, tp, 2 * tk))
        vals_in = ttnn.to_layout(ttnn.reshape(ttnn.slice(blocks, (0, 0, 0), (n, tp, tk)), (1, 1, n, w)), TILE)
        gid_in = ttnn.to_layout(ttnn.reshape(ttnn.slice(blocks, (0, 0, tk), (n, tp, 2 * tk)), (1, 1, n, w)), TILE)
        # 1. every candidate in ascending global-id order (distinct exact keys): the top-k's positions gather the values
        if self.sort_by_id:
            key, p1 = ttnn.topk(ttnn.rsub(gid_in, self.gid_top), k=w, dim=-1, largest=True, sorted=True)
            vals_by_id, gid_by_id = ttnn.gather(vals_in, -1, index=p1), ttnn.rsub(key, self.gid_top)
        else:
            vals_by_id, gid_by_id = vals_in, gid_in
        # 2. the 16 largest values, the position (ascending global id) as the tie field of the key
        tie = ttnn.where(ttnn.lt(vals_by_id, 0.0), self.iota, ttnn.rsub(self.iota, float(w - 1)))
        key2 = ttnn.bitcast(ttnn.bitwise_or(ttnn.bitcast(vals_by_id, U32), ttnn.typecast(tie, U32)), FP32)
        _, pos = ttnn.topk(key2, k=tk, dim=-1, largest=True, sorted=True)
        top = ttnn.gather(
            vals_by_id, -1, index=pos
        )  # merged values (fp32, bf16-exact) / global ids, fp32 TILE [1, 1, n, 16]
        gid = ttnn.gather(gid_by_id, -1, index=pos)
        cu = ttnn.reshape(ttnn.to_layout(self._u32(gid), RM), (n, tk))
        if self.shared:
            ttnn.copy(ttnn.typecast(top, BF16), self.vals)
            ttnn.copy(cu, self.cand)
        c3 = ttnn.reshape(cu, (B, k, tk))
        pred = self.anc if k == 1 else ttnn.concat([self.anc, ttnn.slice(c3, (0, 0, 0), (B, k - 1, tk))], dim=1)
        both = ttnn.concat([ttnn.reshape(pred, (n, tk)), cu], dim=0)  # rows 0..n: the pred ids, n..2n: the candidates
        d = ttnn.sub(ttnn.typecast(ttnn.to_layout(ttnn.reshape(both, (1, 1, 2 * n, tk)), TILE), FP32), self.lo)
        inside = ttnn.multiply(ttnn.ge(d, 0.0), ttnn.lt(d, float(self.per)))  # owned by this chip's shard
        loc = ttnn.reshape(ttnn.to_layout(self._u32(ttnn.where(inside, d, self.perc)), RM), (2 * n, tk))
        ttnn.copy(ttnn.slice(loc, (0, 0), (n, tk)), self.pidx)
        ttnn.copy(ttnn.slice(loc, (n, 0), (2 * n, tk)), self.sidx)

    def run(self, v, ix, gather):
        """pack -> ``gather`` (the collective) -> finish."""
        self.finish(gather(self.pack(v, ix)))

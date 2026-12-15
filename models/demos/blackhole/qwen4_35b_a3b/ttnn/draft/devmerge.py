# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-738 (2b): the DEVICE MERGE of the mesh drafter: the tp per-chip top-16 lists -> the merged top-16 + everything trace B reads, without the host round trip (read of ~7 KB, ``merge_candidates``, 3 uploads: ~1.25 ms of the 5.02 ms
D, G-E4 17:50Z [E]).

The exact host rule is (value DESC, global id ASC) over the tp * 16 candidates (``lockstep.merge_candidates``). On the device it is ONE ``ttnn.topk`` over an order-preserving fp32 KEY that holds the value AND the id:

    key bits = bf16 value bits (the high 16 bits of its fp32 image) | low16,   low16 = 65535 - gid   (value >= 0: a smaller id is a LARGER key)
                                                                                  = gid           (value <  0: a smaller id is a smaller MAGNITUDE = a larger key)

gid < 62080 < 2^16, a bf16 value has 16 significant bits and the fp32 key keeps 32 (the topk of this tree keeps fp32 values at full width: ``fp32_dest_acc_en`` + UnpackToDestFp32). Keys are distinct, so no tie rule of the
topk is involved: the result is the host rule exactly, whatever order each chip's own top-16 returned its ties in. The value and the id are read back out of the key (``& 0xFFFF``, ``^``) and the 16-bit id undone by the sign.
(A value of exactly +-0.0 / a denormal key is not modelled: a logit is never one.)

Per round, on EVERY chip (SPMD, identical results, ~20 small ops on 1-2 tiles):

    pack       (per chip)  value bf16 -> fp32 -> bits;  gid = local id + chip * per;  key;  fp32 RM [1, 1, n, 16]
    all_gather (dim 3)     [1, 1, n, 16 tp]  -- the ONE collective (the model's own ``candidate_gather`` shape and call: fp32 ROW_MAJOR [1,1,32,16] -> dim 3, cluster axis 1, ring)
    finish     topk(16) of the tp * 16 keys;  decode -> merged vals (bf16 TILE) / cand (uint32 RM, global ids);
               pred ids = (the lane's anchor, then the candidates of slot j - 1) -- ``lockstep.pred_ids`` -- and the codebook-shard rows of the pred ids and of the candidates (``lockstep.local_ids``: the local row of an id the
               chip owns, the zero row ``per`` otherwise), written into the persistent tensors trace B reads.

``gather`` is the seam: ``ttnn.all_gather`` on the mesh; the ttsim stand-in (``tests/device_merge_sim.py``: one device, tp view ranks) concatenates the chips' key tensors on dim 3 -- the same layout. Everything the traces hold across a replay is
allocated in ``__init__`` (before any capture); ``finish`` / ``pack`` only write into those (``ttnn.copy``) -- the TraceStage rule.
"""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import PerRank

FP32, BF16, U32, U16 = ttnn.float32, ttnn.bfloat16, ttnn.uint32, ttnn.uint16
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
DRAM = ttnn.DRAM_MEMORY_CONFIG
ID_MAX = 65535.0  # gid < 2^16 (62080)


class DeviceMerge:
    """One K of one rank: ``place`` = ``Mesh`` (the SPMD rank: per-chip constants through ``PerRank``) or a ``ViewRank`` (the ttsim stand-in of chip r). ``outs`` = the persistent ``cand`` [n, 16] uint32 RM, ``vals`` [1, 1, n, 16]
    bf16 TILE, ``pidx`` / ``sidx`` [n, 16] uint32 RM tensors of this rank that trace B reads (written in place). ``shared=False``: this rank's ``cand`` / ``vals`` are written by another rank (the view stand-in: all views share them).
    """

    def __init__(self, place, tp: int, per: int, B: int, k: int, outs: dict, *, topk: int = 16, shared: bool = True):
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
    def _gid_from_low(low_f, vf):
        neg = ttnn.lt(vf, 0.0)
        return ttnn.where(
            neg, low_f, ttnn.rsub(low_f, ID_MAX)
        )  # the 16-bit id field is gid (value < 0) or 65535 - gid; the map is its own inverse

    def pack(self, v, ix):
        """This chip's top-16 (``v`` bf16 TILE [1, 1, n, 16], ``ix`` uint16 TILE local ids) -> the key tensor fp32 ROW_MAJOR [1, 1, n, 16]."""
        vf = ttnn.typecast(v, FP32)
        vb = ttnn.bitcast(vf, U32)
        gid = ttnn.add(ttnn.typecast(ix, FP32), self.base)
        low = ttnn.typecast(self._gid_from_low(gid, vf), U32)
        key = ttnn.bitcast(ttnn.bitwise_or(vb, low), FP32)
        return ttnn.to_layout(key, RM)

    def finish(self, gathered):
        """``gathered`` fp32 RM [1, 1, n, tp * 16] (every chip's keys, chip-major) -> the merged results written into ``vals`` / ``cand`` / ``pidx`` / ``sidx``. Returns nothing (trace outputs are the persistent tensors)."""
        n, tk, B, k = self.n, self.tk, self.B, self.k
        tv, _ = ttnn.topk(
            ttnn.to_layout(gathered, TILE), k=tk, dim=-1, largest=True, sorted=True
        )  # distinct keys: no tie rule involved
        kb = ttnn.bitcast(tv, U32)
        low = ttnn.bitwise_and(kb, 0xFFFF)
        vf = ttnn.bitcast(ttnn.bitwise_xor(kb, low), FP32)  # the bf16 value as fp32 (low 16 bits cleared)
        gid = self._gid_from_low(ttnn.typecast(low, FP32), vf)  # merged global ids, fp32 TILE [1, 1, n, 16]
        cu = ttnn.reshape(ttnn.to_layout(ttnn.typecast(gid, U32), RM), (n, tk))
        if self.shared:
            ttnn.copy(ttnn.typecast(vf, BF16), self.vals)
            ttnn.copy(cu, self.cand)
        c3 = ttnn.reshape(cu, (B, k, tk))
        pred = self.anc if k == 1 else ttnn.concat([self.anc, ttnn.slice(c3, (0, 0, 0), (B, k - 1, tk))], dim=1)
        both = ttnn.concat([ttnn.reshape(pred, (n, tk)), cu], dim=0)  # rows 0..n: the pred ids, n..2n: the candidates
        d = ttnn.sub(ttnn.typecast(ttnn.to_layout(ttnn.reshape(both, (1, 1, 2 * n, tk)), TILE), FP32), self.lo)
        inside = ttnn.multiply(ttnn.ge(d, 0.0), ttnn.lt(d, float(self.per)))  # owned by this chip's shard
        loc = ttnn.reshape(ttnn.to_layout(ttnn.typecast(ttnn.where(inside, d, self.perc), U32), RM), (2 * n, tk))
        ttnn.copy(ttnn.slice(loc, (0, 0), (n, tk)), self.pidx)
        ttnn.copy(ttnn.slice(loc, (n, 0), (2 * n, tk)), self.sidx)

    def run(self, v, ix, gather):
        """pack -> ``gather`` (the collective) -> finish."""
        self.finish(gather(self.pack(v, ix)))

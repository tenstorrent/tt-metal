# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""D-749 R1 (``merge='devk'``, default off): ``devmerge.DeviceMerge`` with its ~60 stock ops replaced by the two ``draft_merge`` single-core programs around the same ONE collective (pack -> ``all_gather`` -> merge). Same interface and
same persistent outputs as ``DeviceMerge`` (``cand`` / ``vals`` / ``pidx`` / ``sidx``), same exact rule (value DESC, global id ASC over the tp * 16 candidates, ``lockstep.merge_candidates``), so ``MeshDrafter`` swaps one class.

The payload carries LOCAL ids (the merge knows the chip of every gathered block: chip-major), so no per-chip constant is needed at pack time; the one per-chip constant is ``chip_base`` (this chip's first global id, a ``PerRank`` uint32
tensor) that turns merged / predecessor ids into codebook shard rows. Everything a trace holds across a replay (the pack buffer included) is allocated in ``__init__``."""

from __future__ import annotations

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.place import PerRank
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_merge import Merge, MergePack

FP32, U32 = ttnn.float32, ttnn.uint32
RM = ttnn.ROW_MAJOR_LAYOUT


class DeviceMergeK:
    mutant = 0  # the sim gate's audit hook: the merge kernel's -DDM_MUTANT
    pack_mutant = 0  # ... and the pack kernel's -DDP_MUTANT

    def __init__(self, place, tp: int, per: int, B: int, k: int, outs: dict, *, topk: int = 16, shared: bool = True):
        if topk != 16:
            raise ValueError("draft_merge: the kernels are written for a top-16")
        if per > 65535 or tp * per >= 1 << 24:
            raise ValueError(f"per-chip shard {per} (tp {tp}): local ids must fit the uint16 of a chip's top-k")
        self.place, self.tp, self.per, self.B, self.k, self.tk, self.shared = place, tp, per, B, k, topk, shared
        self.n = n = B * k
        self.cand, self.vals, self.pidx, self.sidx = outs["cand"], outs["vals"], outs["pidx"], outs["sidx"]
        self.chip_base = place.put(
            PerRank([torch.full((1, 1, 1, topk), c * per, dtype=torch.int32) for c in range(tp)]), U32, RM
        )
        self.anc = place.put(
            torch.zeros(B, 1, topk, dtype=torch.int32), U32, RM
        )  # the lanes' anchors (``set_anchors``)
        self.pk = place.put(
            torch.zeros(1, 1, n, 2 * topk), FP32, RM
        )  # this chip's pack payload (persistent: the all_gather's input)

    def set_anchors(self, anchors):
        x = torch.as_tensor(anchors).to(torch.int32).reshape(self.B, 1, 1).expand(self.B, 1, self.tk).contiguous()
        self.place.refill(self.anc, x, U32, RM)

    def pack(self, v, ix):
        """The chip's top-16 (``v`` bf16 TILE [1, 1, n, 16], ``ix`` uint16 TILE local ids) -> ``self.pk`` fp32 RM [1, 1, n, 32] = [value bits | local ids]."""
        MergePack(self.place.dev, self.n, v, ix, self.pk, mutant=self.pack_mutant).run()
        return self.pk

    def finish(self, gathered):
        """``gathered`` fp32 RM [1, 1, n, tp * 32] -> ``cand`` / ``vals`` / ``pidx`` / ``sidx`` written in place."""
        Merge(
            self.place.dev, self.B, self.k, self.tp, self.per, gathered, self.anc, self.chip_base,
            self.cand, self.vals, self.pidx, self.sidx, shared=self.shared, mutant=self.mutant,
        ).run()  # fmt: skip

    def run(self, v, ix, gather):
        self.finish(gather(self.pack(v, ix)))

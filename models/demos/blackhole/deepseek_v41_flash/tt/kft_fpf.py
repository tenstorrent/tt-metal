# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_TAIL_FPF (call time, default off): the weight stream of the NEXT mHC front program runs inside the fused-tail program before it.

The fused-tail call_post (tt/fuse_tail_ar.py) waits ~10-20 us on the all-reduce with the DRAM idle. With this switch its expand readers that sit on
the projection cores of the next front (mhc_pre.mhc_mixes_cn: S cores, columns >= 4, row-major) stream that front's weight block (4 * TPJ fp32 tiles,
64 KiB at T <= 16) into a resident L1 buffer; the front's projection reader then copies the block from L1 instead of reading it from DRAM.
Same bytes, same CB contents, same compute: bit-identical by construction.

Pairing is by program order: call_post of the attention side prefetches the FFN-side front of the same layer, the MoE call_post the next
layer's attention-side front. ``arm`` records what a call_post enqueued; ``take`` hands the buffer to the front that matches it (same weight
tensor), once. Captured traces replay the same order.
"""

import os

import torch

import ttnn

_RES = {}  # (mesh id, S, NW) -> resident L1 tensor
_ARMED = {}  # mesh id -> id(weight tensor) of the block the last call_post prefetched
TRID = 12  # NOC transaction id of the prefetch reads (the y read of the expand reader takes TRID + 1)


def enabled():
    return os.environ.get("DSV41_KF_TAIL_FPF", "0") == "1"


def proj_cores(md, S):
    """the projection cores of mhc_pre.mhc_mixes_cn: the first S cores of columns >= 4, row-major"""
    g = md.compute_with_storage_grid_size()
    return [(cx, cy) for cy in range(int(g.y)) for cx in range(4, int(g.x))][:S]


def resident(md, S, NW):
    """the persistent L1 tensor (fp32 tiles) holding NW weight tiles on each of the S projection cores (same address on every core)"""
    key = (id(md), S, NW)
    t = _RES.get(key)
    if t is None:
        from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

        mc = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(_merged_set(proj_cores(md, S)), [NW * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
        )
        t = _RES[key] = ttnn.from_torch(
            torch.zeros(S * NW * 32, 32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
    return t


def target(mhc, T, force=False):
    """(weights, S, NW, resident tensor) of the front program ``mhc.mixes_collapse`` runs at T token rows, or None when that front does not take
    the resident path (switch off, not the fused front, a reader variant other than the stock-order FRONT_FAST one). ``force``: whatever the switch.
    """
    if not (enabled() or force) or mhc is None:
        return None
    from models.demos.blackhole.deepseek_v41_flash.tt import mhc_pre
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_mixes2 import proj_plan

    if not mhc.pre_fused_ok(T):
        return None
    lp = os.environ.get("DSV41_MHC_LANEPAR", "0") == "1"
    ff = os.environ.get("DSV41_MHC_FRONT_FAST", "0") == "1" or lp
    if not ff or mhc_pre.mhc_front_xfirst() or mhc_pre.mhc_front_wbf16():
        return None
    Ti = 4 if T <= 4 else 8 if T <= 8 else -(-T // 4) * 4
    tg = 4 if Ti >= 8 and os.environ.get("DSV41_MHC_MIXES_T4", "1") == "1" else 8
    plan = proj_plan(Ti, mhc.dim, mhc.device, tg, T, shared=Ti > 8)
    if mhc_pre.mhc_front_wbank(plan):
        return None
    wt = mhc._wt(plan, bf16=False)
    NW = 4 * plan.TPJ
    return wt, plan.S, NW, resident(mhc.device, plan.S, NW)


def arm(md, wt):
    _ARMED[id(md)] = id(wt)


def take(md, wt):
    """the resident tensor if the last prefetch was ``wt``'s block (consumed: one front per prefetch), else None"""
    if _ARMED.get(id(md)) != id(wt):
        return None
    _ARMED.pop(id(md), None)
    for (mid, _, _), t in _RES.items():
        if mid == id(md) and int(t.shape[0]) == int(wt.shape[0]) * int(wt.shape[2]):
            return t
    return None


def disarm(md):
    _ARMED.pop(id(md), None)


def link(layers):
    """DSV41Decoder.__init__: each decode layer learns the attention-side mHC of the layer after it (its MoE call_post prefetches that front)"""
    seq = [ly for _, ly, _ in layers]
    for a, b in zip(seq, seq[1:] + [None]):
        try:
            a._kft_next_mhc = getattr(b, "mhc_attn", None) if b is not None else None
        except AttributeError:  # (objects that take no attributes: no prefetch)
            pass
    # DSV41_KF_TAIL_FPF_ALLOC=1 (boot time): the buffers exist with the switch off too, so a round A/B whose arms toggle the switch at capture
    # time runs every arm on the same L1 layout
    alloc = enabled() or os.environ.get("DSV41_KF_TAIL_FPF_ALLOC", "0") == "1"
    if alloc and seq and getattr(seq[0], "mhc_attn", None) is not None:
        # the resident buffers now, before any forward: allocated inside a forward they could land under transient L1 tensors and
        # leave a hole above them that shortens every later program's static CB region
        for T in (4, 8, 12, 16):
            target(seq[0].mhc_attn, T, force=True)

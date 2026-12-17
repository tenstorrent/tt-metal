# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_KF_TAIL_FPF (call time, default off): the weight stream of the NEXT mHC front program runs inside the fused-tail program before it.

The fused-tail call_post (tt/fuse_tail_ar.py) waits ~10-20 us on the all-reduce with the DRAM idle. With this switch its expand readers that sit on
the projection cores of the next front (mhc_pre.mhc_mixes_cn: S cores, columns >= 4, row-major) stream that front's weight block (4 * TPJ fp32 tiles,
64 KiB at T <= 16) into an L1 buffer; the front's projection reader then copies the block from L1 instead of reading it from DRAM.
Same bytes, same CB contents, same compute: bit-identical by construction.

The buffer is an ordinary (not persistent) L1 tensor: allocated by the call_post that fills it and freed once the front that reads it is
enqueued, so its L1 is taken only between those two programs (their static CBs must fit below it), not for the whole round.

Pairing is by program order: call_post of the attention side prefetches the FFN-side front of the same layer, the MoE call_post the next
layer's attention-side front. ``arm`` records what a call_post enqueued; ``take`` hands the buffer to the front that matches it (same weight
tensor), once. Captured traces replay the same order.
"""

import os

import ttnn

_ARMED = {}  # mesh id -> (id(weight tensor), L1 buffer) of the block the last call_post prefetched
TRID = 12  # NOC transaction id of the prefetch reads (the y read of the expand reader takes TRID + 1)


def enabled():
    return os.environ.get("DSV41_KF_TAIL_FPF", "0") == "1"


def proj_cores(md, S):
    """the projection cores of mhc_pre.mhc_mixes_cn: the first S cores of columns >= 4, row-major"""
    g = md.compute_with_storage_grid_size()
    return [(cx, cy) for cy in range(int(g.y)) for cx in range(4, int(g.x))][:S]


def new_buffer(md, S, NW):
    """an L1 tensor (fp32 tiles) of NW weight tiles on each of the S projection cores (same address on every core)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_merged_set(proj_cores(md, S)), [NW * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.allocate_tensor_on_device(ttnn.Shape([S * NW * 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, md, mc)


def target(mhc, T):
    """(weights, S, NW) of the front program ``mhc.mixes_collapse`` runs at T token rows, or None when that front does not take the
    prefetched path (switch off, not the fused front, a reader variant other than the stock-order FRONT_FAST one)."""
    if not enabled() or mhc is None:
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
    return mhc._wt(plan, bf16=False), plan.S, 4 * plan.TPJ


def arm(md, wt, buf):
    """a call_post enqueued the prefetch of ``wt``'s blocks into ``buf`` (a block no front took is freed: nothing reads it)"""
    old = _ARMED.pop(id(md), None)
    if old is not None:
        ttnn.deallocate(old[1])
    _ARMED[id(md)] = (id(wt), buf)


def take(md, wt):
    """the L1 buffer if the last prefetch was ``wt``'s block (one front per prefetch; the caller frees it after enqueuing the front), else None"""
    got = _ARMED.get(id(md))
    if got is None or got[0] != id(wt):
        return None
    del _ARMED[id(md)]
    return got[1]


def link(layers):
    """DSV41Decoder.__init__: each decode layer learns the attention-side mHC of the layer after it (its MoE call_post prefetches that front)"""
    seq = [ly for _, ly, _ in layers]
    for a, b in zip(seq, seq[1:] + [None]):
        try:
            a._kft_next_mhc = getattr(b, "mhc_attn", None) if b is not None else None
        except AttributeError:  # (objects that take no attributes: no prefetch)
            pass

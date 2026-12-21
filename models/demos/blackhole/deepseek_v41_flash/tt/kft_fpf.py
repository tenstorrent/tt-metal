# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Weight prefetch under the all-reduce (call time, default off): the fused-tail call_post (tt/fuse_tail_ar.py) waits ~10-20 us on the all-reduce
with the DRAM idle; with these switches its kernels stream the weight blocks of the NEXT programs into L1 buffers on the cores that will use them.

  DSV41_KF_TAIL_FPF=1: the next mHC front (mhc_pre.mhc_mixes_cn): projection core r (S cores, columns >= 4, row-major) gets its 4 * TPJ fp32 tiles
      (64 KiB at T <= 16); its projection reader copies them from L1 (define KFT_FPF) instead of reading DRAM.
  DSV41_KF_TAIL_RPF=1: the router of the same layer (attention-side call_post only; router + shared expert, tt/router_shared.py): router core
      (n, s) gets the KS tiles of its K slice (64 KiB bf16 at S = 5); router_mm_reader copies them from L1 (define KFT_RPF), so the router reads
      no DRAM and the shared-expert stream starts at once.

Same bytes in the same CBs, same compute: bit-identical by construction.

A job = (kind, source tensor, page bytes, pages per core, page stride, {core: first page}); its buffer is an ordinary (not persistent) L1 tensor,
allocated by the call_post that fills it and freed once the program that reads it is enqueued, so its L1 is taken only between those programs.
Pairing is by program order: ``arm`` records what a call_post enqueued, ``take`` hands the buffer to the program reading that source tensor,
once. Captured traces replay the same order.
"""

import os

import ttnn

_ARMED = {}  # (mesh id, kind) -> (id(source tensor), L1 buffer)
TRID = 12  # NOC transaction id of the prefetch reads (the y read of the expand reader takes TRID + 1)


def enabled():
    return os.environ.get("DSV41_KF_TAIL_FPF", "0") == "1"


def rpf_enabled():
    return os.environ.get("DSV41_KF_TAIL_RPF", "0") == "1"


def proj_cores(md, S):
    """the projection cores of mhc_pre.mhc_mixes_cn: the first S cores of columns >= 4, row-major"""
    g = md.compute_with_storage_grid_size()
    return [(cx, cy) for cy in range(int(g.y)) for cx in range(4, int(g.x))][:S]


def new_buffer(md, job):
    """an L1 tensor of the job's pages on each of its cores (same address on every core)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    cores = sorted(job["bases"], key=lambda c: (c[1], c[0]))
    rows = job["count"] * 32
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_merged_set(cores), [rows, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.allocate_tensor_on_device(ttnn.Shape([len(cores) * rows, 32]), job["dtype"], ttnn.TILE_LAYOUT, md, mc)


def front_job(mhc, T):
    """the prefetch job of the front program ``mhc.mixes_collapse`` runs at T token rows, or None when that front does not take the prefetched
    path (switch off, not the fused front, a reader variant other than the stock-order FRONT_FAST one)."""
    if not enabled() or mhc is None:
        return None
    from models.demos.blackhole.deepseek_v41_flash.tt import mhc_pre
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_mixes2 import proj_plan

    if not mhc.pre_fused_ok(T):
        return None
    lp = os.environ.get("DSV41_MHC_LANEPAR", "0") == "1"
    ff = os.environ.get("DSV41_MHC_FRONT_FAST", "0") == "1" or lp
    if not ff or mhc_pre.mhc_front_wbf16():
        return None
    Ti = 4 if T <= 4 else 8 if T <= 8 else -(-T // 4) * 4
    tg = 4 if Ti >= 8 and os.environ.get("DSV41_MHC_MIXES_T4", "1") == "1" else 8
    plan = proj_plan(Ti, mhc.dim, mhc.device, tg, T, shared=Ti > 8)
    if mhc_pre.mhc_front_wbank(plan):
        return None
    wt = mhc._wt(plan, bf16=False)
    NW = 4 * plan.TPJ
    fz = mhc_pre.fzmhc_flags(plan.G, ff, mhc_pre.mhc_front_xfirst(), False, False, T)
    KS = (
        2 if fz and fz["gs"] and plan.G >= 2 and not mhc_pre.mhc24(T) else 1
    )  # DSV41_FZMHC gs: the twin projection cores (the next S cores) get the same blocks; DSV41_RFD_MHC24 (T > 16): the primaries only
    # (the twins, rows 5..9 of columns >= 4, include the T=24 call_post's reducer row 7), each twin copies its primary's buffer
    bases = {c: (k % plan.S) * NW for k, c in enumerate(proj_cores(mhc.device, plan.S * KS))}
    return dict(kind="front", src=wt, page=4096, count=NW, stride=1, bases=bases, dtype=ttnn.float32)


def rpfs_enabled():
    """DSV41_FZTAIL_RPFS=1 (call time): the router weights are prefetched for the STANDALONE router too (T 9..16: the layers that run the
    tensor-parallel shared expert and the one-program router as separate programs, B=16 k=3 and B=8 k=5)"""
    return os.environ.get("DSV41_FZTAIL_RPFS", "0") == "1"


def router_job(gate, T, standalone=False):
    """the prefetch job of the router + shared-expert program at T token rows (tt/router_shared.py), or None when it would not run or not
    take the prefetched path (switch off, T > 16, a router reader variant other than the stock one). ``standalone``: the job of the
    one-program router that runs alone (DSV41_FZTAIL_RPFS, router.DSV41Gate._forward_fused2), on the 'wide' cores"""
    if standalone:
        if not rpfs_enabled() or gate is None or T > 16 or not hasattr(gate, "fused2_program"):
            return None
        if os.environ.get("DSV41_ROUTER", "fused") != "fused2":
            return None
    else:
        if not rpf_enabled() or gate is None or T > 16 or not hasattr(gate, "fused2_program"):
            return None
        if os.environ.get("DSV41_ROUTER_SHARED", "0") != "1" or os.environ.get("DSV41_ROUTER", "fused") != "fused2":
            return None
    from models.demos.blackhole.deepseek_v41_flash.tt import router_mm as RM
    from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS

    if RM.router_rbank() or RM.router_wbfp8() or os.environ.get("DSV41_ROUTER_STREAM", "0") == "1":
        return None
    S = gate.fused2_s()
    if RM.KT % S:
        return None
    KS, NC = RM.KT // S, RM.NT * S
    chain = S > 1 and os.environ.get("DSV41_ROUTER_CHAIN", "0") == "1"
    wk = gate._mm_consts(S)[0]
    cores = RS.router_cores(S, "wide" if standalone else None)
    bases = {}
    for n in range(RM.NT):
        for s in range(S):
            c = cores[n * S + s]
            bases[(c.x, c.y)] = n * S + ((S - 1 - s) if chain else s)  # weight core index kw0 (router_mm_reader.cpp)
    return dict(
        kind="router", src=wk, page=2048, count=KS, stride=NC, bases=bases, dtype=ttnn.bfloat16, standalone=standalone
    )


def arm(md, job, buf):
    """a call_post enqueued ``job`` into ``buf`` (an earlier buffer of the same kind that no program took is freed: nothing reads it)"""
    key = (id(md), job["kind"])
    old = _ARMED.pop(key, None)
    if old is not None:
        ttnn.deallocate(old[1])
    _ARMED[key] = (id(job["src"]), buf)


def take(md, kind, src):
    """the L1 buffer if the last prefetch of ``kind`` was ``src``'s (one program per prefetch; the caller frees it after enqueuing its program)"""
    key = (id(md), kind)
    got = _ARMED.get(key)
    if got is None or got[0] != id(src):
        return None
    del _ARMED[key]
    return got[1]


def release(md, kind):
    """free a ``kind`` buffer no program took (its window is over)"""
    old = _ARMED.pop((id(md), kind), None)
    if old is not None:
        ttnn.deallocate(old[1])


def link(layers):
    """DSV41Decoder.__init__: each decode layer learns the attention-side mHC of the layer after it (its MoE call_post prefetches that front)"""
    seq = [ly for _, ly, _ in layers]
    for a, b in zip(seq, seq[1:] + [None]):
        try:
            a._kft_next_mhc = getattr(b, "mhc_attn", None) if b is not None else None
        except AttributeError:  # (objects that take no attributes: no prefetch)
            pass

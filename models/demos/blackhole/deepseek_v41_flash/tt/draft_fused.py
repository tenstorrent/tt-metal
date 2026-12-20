# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused programs of the MTP drafter (``ttnn.generic_op``), each behind a default-off call-time flag and bit-exact against the stock op chain it replaces.

DSV41_DRAFT_POSTFUSE=1  ``post_concat_tiles``: the drafter's post-SDPA glue (inverse RoPE + head concat) from the TILE paged-SDPA output.
DSV41_DRAFT_ARGPACK=1   ``argpack``: the local half of the markov-step sampler (argmax + (max, index) pair tile) as one multi-core program.
DSV41_DRAFT_KVW=1       ``kv_rows_write``: the drafter's paged_update_cache calls of one stage (5 block slots, n ring rows of write_main) as one
                        program reading the rows from DRAM (no height-sharded copy).
DSV41_DRAFT_ROPEROWS=1  ``rope_rows``: the full-width RoPE rows of the drafter's step states (verify + draft position sets) straight from the
                        compact cos / sin tables (embedding, concat, to_layout, neg x 2 sets -> one program).
DSV41_DRAFT_STATEFUSE=1 ``draft_state``: the whole drafter step-state build of a round (both RoPE sets, ring slot vectors, frontier mask) as one
                        program (~40 tiny ops); supersedes DSV41_DRAFT_ROPEROWS.
DSV41_DRAFT_PAIRSEL_TILE=1 (tt/mtp.py, tt/pair_select.py) the markov step's pair_select also writes the next step's embedding row as a
                        TILE tensor (no single-core to_layout per step).
DSV41_DRAFT_QKPOST=1    (tt/mtp.py) the drafter attention front through qk_norm + qk_heads.
DSV41_DRAFT_WMROWS=1    (tt/mtp.py) write_main's RoPE'd cache rows through qk_heads (``wm_rows_fused``).
DSV41_DRAFT_NORMS=1     ``row_norm``: the 5120-wide main / head norms and the three kv norms of write_main on several cores per row, with the
                        reference's reduction order.
DSV41_DRAFT_STREAM4=1   ``stream4``: the drafter's 4 fp32 input streams straight from the embedding table (embedding, concat, tilize -> one
                        program).
DSV41_DRAFT_MADD=1      ``madd_argpack``: the markov step's logits + bias add and the local argmax / pair tile as one program (slice,
                        untilize, add, argpack -> one; needs DSV41_DRAFT_ARGPACK).
DSV41_DRAFT_CONFBF=1    (tt/mtp.py) the confidence head's matmuls on the bf16 operands with an fp32 output (no typecast of xb, half the bytes).
DSV41_DRAFT_ROUTER_PRE=1 ``router_pre``: the drafter gate's two adds (softplus / sqrt activations + zero, + bias) as one program.
DSV41_DRAFT_CONFQ=1     ``conf_quant``: the confidence quantization (slice, sigmoid, multiply, untilize, typecast, reshape) as one program.
DSV41_HEAD_STREAM4=1    (tt/device_head.py) the verify round's 4 fp32 input streams through ``stream4`` (the DSV41_EMBED_RM chain).
DSV41_SPEC_ACCEPT_FUSE=1 ``accept_glue``: the spec round's accept step (match count, cap / force, bonus token, frontier, commit index) as one
                        program (tt/spec_decoder.py, with DSV41_SPEC_COMMIT_GATHER).
DSV41_HEAD_NORMAPPLY=1  ``head_norm_apply``: the verify head's norm tail (add eps, rsqrt, two multiplies, bf16 typecast) as one program.
DSV41_HEAD_ARGPACK=1    (tt/device_head.py) the verify sampler: ``argtile`` (local argmax + pair tile from the TILE logits), the lean
                        all-gather, ``pair_tok`` (best column, token) instead of ~20 programs.
DSV41_HEAD_COLLTAIL=1   ``head_collapse_tail``: the verify head's reshape of the collapse rows, bf16 round trip and square as one program.
DSV41_HEAD_COLLFUSE=1   ``head_collapse_fused``: the verify head's hc_pre collapse matmul and the collapse tail as one program
                        (supersedes DSV41_HEAD_COLLTAIL).
DSV41_SPEC_TAPCAT=1     ``tap_concat``: the spec round's hidden taps (3 reshapes, concat, bf16 typecast) as one program (tt/spec_decoder.py).
DSV41_SPEC_TAPMEAN=1    ``tap_hidden``: each hidden tap (the mean over the 4 streams: clone, pad fill, reduce) written straight into its
                        columns of the bf16 hidden, one program per tap reading the 4 stream rows only (supersedes DSV41_SPEC_TAPCAT).
"""

import math
import os
import struct

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "draft_kernels")
AKDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_kernels")
TS = 16  # 32-column tiles of a 512-wide row


def flag(name):
    return os.environ.get(name, "0") == "1"


def _kernel(path, core_set, ct, rt, cfg, common, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=path,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=cfg,
        defines=list(defines),
    )


def _crs(cores):
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_pre import _merged_set

    return _merged_set(list(cores))


def unfused_rotation(T):
    """True where the stock drafter rotates the SDPA output with the unfused formula addcmul(o * c, o @ P, s), False where it runs
    ``rope_inplace`` (x @ R): the branch taken by ``_PagedMixin._finish`` / ``DSV41Attention._rope_inv`` for T <= 32."""
    if T <= 8 or T % 8 == 0:
        return os.environ.get("DSV41_ATTN_FUSED_ROPE", "1") != "1"
    return not (
        os.environ.get("DSV41_SPEC_FINISH_FUSED_ROPE", "0") == "1" and os.environ.get("DSV41_ATTN_POSTFUSE", "0") != "1"
    )


def wm_rows_fused(T):
    """DSV41_DRAFT_WMROWS=1: write_main builds its RoPE'd cache rows with ``qk_heads`` (kv + zero q) instead of to_layout + pad + to_layout +
    rope_inplace; only where the stock rotation is rope_inplace (DSV41_DRAFT_WM_FUSED_ROPE=1, DSV41_ATTN_FUSED_ROPE on) and T <= 32.
    """
    return (
        flag("DSV41_DRAFT_WMROWS")
        and os.environ.get("DSV41_DRAFT_WM_FUSED_ROPE", "0") == "1"
        and os.environ.get("DSV41_ATTN_FUSED_ROPE", "1") == "1"
        and T <= 32
    )


def post_concat_tiles(o, c, s, users, nh):
    """o: paged-SDPA output [1,T,nh,512] bf16 TILE DRAM (row h of user t's tile row = head h), c / s: [1,T,1,512] bf16 TILE cos / negated-sin
    tables -> [1,1,32,nh*512] bf16 TILE DRAM (row t = user t, columns h*512 + d), dims 448..511 of every head rotated like the stock drafter.
    Replaces (rotation, pad, to_memory_config, nlp_concat_heads_decode, to_memory_config). Rows >= T of the output are not written (stale memory,
    as with ``attn_fused.rope_concat``; every consumer up to the all-reduce is row-independent and the caller views T rows).
    """
    T = users
    assert 1 <= T <= 32 and nh <= 32
    assert o.dtype == ttnn.bfloat16 and o.layout == ttnn.TILE_LAYOUT and int(o.shape[-1]) == 512
    assert c.dtype == ttnn.bfloat16 and s.dtype == ttnn.bfloat16
    mesh = o.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    rc = allc[: 2 * T]
    units = 14 * T
    npass = min(units, len(allc) - 2 * T)
    pc = allc[2 * T : 2 * T + npass]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32, nh * 512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    unf = unfused_rotation(T)
    bf = ttnn.bfloat16
    X, R, SC, O, P, R2, RI, M, PP = 0, 1, 2, 4, 5, 6, 7, 8, 9
    rset, pset = _crs(rc), _crs(pc)
    cbs = [
        _cb(rset, X, 1, 2048, bf),
        _cb(rset, R, 1, 2048, bf),
        _cb(rset, SC, 1, 256, bf),
        _cb(rset, O, 1, 2048, bf),
        _cb(pset, P, 1, 2048, bf),
        _cb(rset, R2, 1, 2048, bf),
        _cb(rset, RI, 1, 2048, bf),
        _cb(rset, M, 1, 2048, bf),
        _cb(rset, PP, 1, 2048, bf),
    ]
    rt = ttnn.RuntimeArgs()
    for w, (cx, cy) in enumerate(rc):
        rt[cx][cy] = [w]
    prt = ttnn.RuntimeArgs()
    base, rem, u0 = units // npass, units % npass, 0
    for i, (cx, cy) in enumerate(pc):
        cnt = base + (1 if i < rem else 0)
        prt[cx][cy] = [u0, cnt]
        u0 += cnt
    reader = _kernel(
        f"{KDIR}/dpost_reader.cpp",
        rset,
        [X, R, SC, TS, int(unf), R2, RI] + _acc(o) + _acc(c) + _acc(s),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [o.buffer_address(), c.buffer_address(), s.buffer_address()],
    )
    writer = _kernel(
        f"{AKDIR}/post_writer.cpp",
        rset,
        [O, nh] + _acc(out) + [0, 160, 14],
        rt,
        ttnn.WriterConfigDescriptor(),
        [out.buffer_address()],
    )
    compute = _kernel(
        f"{AKDIR}/post_compute.cpp",
        rset,
        [X, R, O, int(unf), R2, RI, M, PP],
        ttnn.RuntimeArgs(),
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=not unf),
        [],
    )
    passk = _kernel(
        f"{KDIR}/dpost_pass.cpp",
        pset,
        [P, nh, TS] + _acc(o) + _acc(out),
        prt,
        ttnn.ReaderConfigDescriptor(),
        [o.buffer_address(), out.buffer_address()],
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute, passk], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0xD01, T, nh, unf, tuple(_acc(o)), tuple(_acc(c)), tuple(_acc(s)), tuple(_acc(out))
    )
    ttnn.generic_op([o, c, s, out], prog)
    return out


def kv_rows_write(cache, src, idxs, pt, groups):
    """``for idx in idxs: paged_update_cache(cache, <src height-sharded one tile row per core>, update_idxs_tensor=idx, page_table=pt)`` as one
    program reading src straight from DRAM. cache: bf16 TILE [NB,1,BS,512] DRAM; src: bf16 TILE [1,T,R,512] (row 0 of tile row b = input row b);
    idxs: int32 ROW_MAJOR [T] (-1 = skip); pt: int32 ROW_MAJOR [T,PW]; groups: the input rows of each page-table user (rows of different groups
    never share a cache tile: one core per group replays the calls in order)."""
    io, prog = kv_rows_write_desc(cache, src, idxs, pt, groups)
    from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

    io, prog = _FZD.host_comb(src.device(), io, prog)
    ttnn.generic_op(io, prog)
    return cache


def kv_rows_write_desc(cache, src, idxs, pt, groups, core_base=0):
    """kv_rows_write as (io tensors, ProgramDescriptor) without running it; ``core_base``: index of its first core in the row-major grid."""
    T, BS, PW = int(src.shape[1]), int(cache.shape[2]), int(pt.shape[-1])
    assert cache.dtype == ttnn.bfloat16 and cache.layout == ttnn.TILE_LAYOUT and int(cache.shape[1]) == 1
    assert src.dtype == ttnn.bfloat16 and src.layout == ttnn.TILE_LAYOUT and int(src.shape[-1]) == 512
    assert int(cache.shape[-1]) == 512 and BS % 32 == 0 and 1 <= len(idxs) <= 8
    assert sorted(b for g in groups for b in g) == list(range(T))
    mesh = src.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][core_base:]
    assert len(groups) <= len(allc)
    cores = allc[: len(groups)]
    maxr = max(len(g) for g in groups)
    NI = len(idxs)
    scratch = maxr * 32 * 64 + NI * (-(-T * 4 // 64) * 64) + maxr * (-(-PW * 4 // 64) * 64)
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    for (cx, cy), g in zip(cores, groups):
        rt[cx][cy] = [len(g)] + sorted(g)
    CB = 0
    kern = _kernel(
        f"{KDIR}/kvw.cpp",
        core_set,
        [CB, NI, T, PW, BS, maxr] + _acc(src) + _acc(pt) + _acc(idxs[0]) + _acc(cache),
        rt,
        ttnn.WriterConfigDescriptor(),
        [src.buffer_address(), pt.buffer_address(), cache.buffer_address()] + [i.buffer_address() for i in idxs],
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, scratch, ttnn.bfloat16)])
    prog.custom_program_hash = _hash(
        0xD04,
        T,
        NI,
        PW,
        BS,
        tuple(tuple(sorted(g)) for g in groups),
        tuple(_acc(src)),
        tuple(_acc(pt)),
        tuple(_acc(idxs[0])),
        tuple(_acc(cache)),
        *((("base", core_base),) if core_base else ()),
    )
    return [src, pt] + list(idxs) + [cache], prog


def rope_rows(c_tab, s_tab, idxs):
    """c_tab / s_tab: compact bf16 ROW_MAJOR [P,64] cos / sin tables (rope_compact.CompactRope.t), idxs: one or two uint32 ROW_MAJOR [T,1] position
    tensors -> per set (Ch, Sh, nSh), each bf16 TILE [1,T,1,512] DRAM: ``full("C")`` / ``full("S")`` / ``neg(full("S"))`` of the looked-up rows.
    """
    assert 1 <= len(idxs) <= 2
    assert c_tab.dtype == ttnn.bfloat16 and c_tab.layout == ttnn.ROW_MAJOR_LAYOUT and int(c_tab.shape[-1]) == 64
    assert s_tab.dtype == ttnn.bfloat16 and s_tab.layout == ttnn.ROW_MAJOR_LAYOUT and int(s_tab.shape[-1]) == 64
    mesh = c_tab.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    Ts = [int(i.shape[0]) for i in idxs]
    for i in idxs:
        assert i.dtype == ttnn.uint32 and i.layout == ttnn.ROW_MAJOR_LAYOUT and int(i.shape[-1]) == 1
    assert sum(Ts) <= len(allc)
    outs = []
    for T in Ts:
        mk = lambda: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, T, 1, 512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        outs.append((mk(), mk(), mk()))
    cores = allc[: sum(Ts)]
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    w = 0
    for si, T in enumerate(Ts):
        for t in range(T):
            cx, cy = cores[w]
            rt[cx][cy] = [si, t]
            w += 1
    idx2 = list(idxs) + [idxs[0]] * (2 - len(idxs))
    outs2 = outs + [outs[0]] * (2 - len(outs))
    common = [i.buffer_address() for i in idx2] + [c_tab.buffer_address(), s_tab.buffer_address()]
    common += [t.buffer_address() for o in outs2 for t in o]
    CB = 0
    kern = _kernel(
        f"{KDIR}/rope_rows.cpp",
        core_set,
        [CB] + _acc(idxs[0]) + _acc(c_tab) + _acc(outs[0][0]),
        rt,
        ttnn.WriterConfigDescriptor(),
        common,
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, 8 * 2048 + 320, ttnn.bfloat16)]
    )
    prog.custom_program_hash = _hash(
        0xD05, tuple(Ts), tuple(_acc(idxs[0])), tuple(_acc(c_tab)), tuple(_acc(outs[0][0]))
    )
    io = list(idxs) + [c_tab, s_tab] + [t for o in outs for t in o]
    ttnn.generic_op(io, prog)
    return outs


def _rm_pages(t):
    """(page bytes, elements per page) of a 4-byte row-major interleaved tensor, read from its buffer: the logical shape of a reshaped
    tensor need not match the paging of the data."""
    assert t.layout == ttnn.ROW_MAJOR_LAYOUT
    pb = int(t.buffer_page_size())
    assert pb % 4 == 0
    return pb, pb // 4


def draft_state(c_tab, s_tab, mask_tab, pos_v, f_rows, U, n, nh, ring):
    """``DraftState.build_both`` as ONE program. c_tab / s_tab: compact bf16 ROW_MAJOR [P,64] cos / sin tables, mask_tab: bf16 ROW_MAJOR [P,L_D]
    frontier-mask table, pos_v: int32 ROW_MAJOR (T_v = U n elements), f_rows: int32 ROW_MAJOR (T_d = 5 U elements) -> (st_v, st_d):
    st_v = {Ch, Sh, nSh: bf16 TILE [1,T_v,1,512], ring_j: n x int32 ROW_MAJOR [T_v]}, st_d = {Ch, Sh, nSh: [1,T_d,1,512], mask: bf16 TILE
    [T_d,1,nh,L_D]}, the tensors build_both returns (draft positions f + r // U + 1)."""
    Tv, Td = U * n, 5 * U
    vol = lambda t: math.prod(int(d) for d in t.shape)
    assert vol(pos_v) == Tv and vol(f_rows) == Td and n <= 32 and Tv <= 32 and 1 <= nh <= 16
    for t in (pos_v, f_rows):
        assert t.dtype == ttnn.int32 and t.layout == ttnn.ROW_MAJOR_LAYOUT
    for t in (c_tab, s_tab, mask_tab):
        assert t.dtype == ttnn.bfloat16 and t.layout == ttnn.ROW_MAJOR_LAYOUT
    assert int(c_tab.shape[-1]) == 64 and int(s_tab.shape[-1]) == 64
    L_D = int(mask_tab.shape[-1])
    assert L_D % 32 == 0
    mesh = pos_v.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    assert Tv + Td + 1 <= len(allc)
    rope_out = lambda T: tuple(
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, T, 1, 512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(3)
    )
    ov, od = rope_out(Tv), rope_out(Td)
    mask = ttnn.allocate_tensor_on_device(
        ttnn.Shape([Td, 1, nh, L_D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    ring_j = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([Tv]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(n)
    ]
    cores = allc[: Tv + Td + 1]
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [0, i] if i < Tv else ([1, i - Tv] if i < Tv + Td else [2, 0])
    pos_pb, pos_epp = _rm_pages(pos_v)
    f_pb, f_epp = _rm_pages(f_rows)
    common = [
        pos_v.buffer_address(),
        f_rows.buffer_address(),
        c_tab.buffer_address(),
        s_tab.buffer_address(),
        mask_tab.buffer_address(),
    ]
    common += [t.buffer_address() for t in ov + od] + [mask.buffer_address()] + [t.buffer_address() for t in ring_j]
    ceil64 = lambda b: -(-b // 64) * 64
    MT = L_D // 32
    scratch = (8 + MT) * 2048 + -(-Tv // pos_epp) * ceil64(pos_pb) + ceil64(f_pb) + 256 + ceil64(L_D * 2) + n * 128
    CB = 0
    ct = [CB, U, n, Tv, pos_pb, pos_epp, f_pb, f_epp, nh, L_D * 2, ring]
    ct += _acc(pos_v) + _acc(f_rows) + _acc(c_tab) + _acc(mask_tab) + _acc(ov[0]) + _acc(ring_j[0])
    kern = _kernel(f"{KDIR}/draft_state.cpp", core_set, ct, rt, ttnn.WriterConfigDescriptor(), common)
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, scratch, ttnn.bfloat16)])
    prog.custom_program_hash = _hash(0xD06, tuple(ct))
    io = [pos_v, f_rows, c_tab, s_tab, mask_tab] + list(ov + od) + [mask] + ring_j
    from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

    io, prog = _FZD.host_guest(mesh, io, prog)
    ttnn.generic_op(io, prog)
    st_v = dict(zip(("Ch", "Sh", "nSh"), ov), ring_j=ring_j)
    st_d = dict(zip(("Ch", "Sh", "nSh"), od), mask=mask)
    return st_v, st_d


def argpack(lg, max_cores_per_row=64):
    """lg: fp32 ROW_MAJOR [1,1,U,V] DRAM (this mesh column's biased logits, U <= 16, V % 16 == 0) -> fp32 TILE [1,1,U,64] DRAM, row u =
    [max_u, 0 x 31, float(argmax_u), 0 x 31], rows >= U zero: the ``both`` tensor of ``DSV41DeviceHead.sample_pair_rm(tile_pairs=True)``.
    Each row is split over C cores (C * U <= the worker grid); see draft_kernels/argpack.cpp for the order policy."""
    U, V = int(lg.shape[2]), int(lg.shape[3])
    assert int(lg.shape[0]) == 1 and int(lg.shape[1]) == 1 and 1 <= U <= 16 and V % 16 == 0
    assert lg.dtype == ttnn.float32 and lg.layout == ttnn.ROW_MAJOR_LAYOUT
    mesh = lg.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    C = max(1, min(max_cores_per_row, len(allc) // U))
    per_core = -(-V // C)
    L = -(-per_core // 16) * 16  # a multiple of 16 elements: 64 B aligned DRAM reads
    C = -(-V // L)
    cores = allc[: U * C]
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, U, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt = ttnn.RuntimeArgs()
    for u in range(U):
        rx, ry = cores[u * C]
        red = mesh.worker_core_from_logical_core(ttnn.CoreCoord(rx, ry))
        for c in range(C):
            cx, cy = cores[u * C + c]
            e0 = c * L
            rt[cx][cy] = [u, c, e0, min(L, V - e0), red.x, red.y]
    CIN, CPART, COUT = 0, 1, 2
    f32 = ttnn.float32
    cbs = [_cb(core_set, CIN, 1, L * 4, f32), _cb(core_set, CPART, 1, C * 16, f32), _cb(core_set, COUT, 1, 4096, f32)]
    kern = _kernel(
        f"{KDIR}/argpack.cpp",
        core_set,
        [CIN, CPART, COUT, C, U, V * 4] + _acc(lg) + _acc(out),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [lg.buffer_address(), out.buffer_address()],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[kern], semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)], cbs=cbs
    )
    prog.custom_program_hash = _hash(0xD03, U, V, C, L, tuple(_acc(lg)), tuple(_acc(out)))
    ttnn.generic_op([lg, out], prog)
    return out


RN_GX = 4  # worker columns 0..3 are contiguous in physical NOC coordinates (the reducer addresses its group by physical offset)


def row_norm_ok(y, T):
    """True where ``row_norm`` takes y: bf16 TILE interleaved DRAM, one tile row (T <= 32)."""
    mc = y.memory_config()
    return (
        y.dtype == ttnn.bfloat16
        and y.layout == ttnn.TILE_LAYOUT
        and mc.buffer_type == ttnn.BufferType.DRAM
        and not mc.is_sharded()
        and T <= 32
    )


def row_norm(y, gamma, T, segs, eps=1e-20):
    """DSV41_DRAFT_NORMS=1: ``ttnn.rms_norm`` (default compute config) of column segments of y, bit for bit, on several cores per segment.
    y: [1,1,T,W] bf16 TILE DRAM; gamma: bf16 TILE [1,1,1,W] (row 0 = the weights of every segment, same columns as y); segs: [(first column tile,
    tiles, cores)] -> one [1,1,T,32 * tiles] bf16 TILE DRAM output per segment. The qk_norm kernels (attn_kernels/qkn_*.cpp): every core squares
    its own tiles; the reducer (first core of the segment) reduces ALL square tiles of the segment in column order, the order of the
    reference's single reduce_tile chain (a split sum changes the roundings), and sends rs back; every core normalises its own tiles.
    """
    import struct

    assert row_norm_ok(y, T) and gamma.dtype == ttnn.bfloat16 and gamma.layout == ttnn.TILE_LAYOUT
    mesh = y.device()
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, 32 * n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        for _, n, _ in segs
    ]
    NC = sum(c for _, _, c in segs)
    gy = -(-NC // RN_GX)
    cores = [(k % RN_GX, k // RN_GX) for k in range(NC)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy in cores])
    p0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    p1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(RN_GX - 1, gy - 1))
    assert p1.x - p0.x == RN_GX - 1 and p1.y - p0.y == gy - 1, (p0, p1)
    fb = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    gmax = wall = 0
    k = 0
    for si, (j0, n, c) in enumerate(segs):
        assert n % c == 0, (n, c)
        gpc = n // c
        gmax, wall = max(gmax, gpc), max(wall, n)
        gb = k
        for kl in range(c):
            cx, cy = cores[k]
            rt_r[cx][cy] = [int(kl == 0), gb, c, kl, j0 + kl * gpc, gpc, fb(eps)]
            rt_w[cx][cy] = [si, kl * gpc, gpc]
            rt_c[cx][cy] = [gpc, fb(1.0 / (32 * n)), int(kl == 0), n]
            k += 1
    bf = ttnn.bfloat16
    X, W, SC, EPS, SQ, SQALL, EX, RS, XR, O = range(10)
    cbs = [
        _cb(core_set, X, gmax, 2048, bf),
        _cb(core_set, W, gmax, 2048, bf),
        _cb(core_set, SC, 1, 2048, bf),
        _cb(core_set, EPS, 1, 2048, bf),
        _cb(core_set, SQ, gmax, 2048, bf),
        _cb(core_set, SQALL, wall, 2048, bf),
        _cb(core_set, EX, 1, 2048, bf),
        _cb(core_set, RS, 1, 2048, bf),
        _cb(core_set, XR, gmax, 2048, bf),
        _cb(core_set, O, gmax, 2048, bf),
    ]
    reader = _kernel(
        f"{AKDIR}/qkn_reader.cpp",
        core_set,
        [X, W, SC, EPS, SQ, SQALL, RS, p0.x, p0.y, RN_GX] + _acc(y) + _acc(gamma),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        [y.buffer_address(), gamma.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/rn_writer.cpp",
        core_set,
        [O] + _acc(outs[0]),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        [o.buffer_address() for o in outs],
    )
    compute = _kernel(
        f"{AKDIR}/qkn_compute.cpp",
        core_set,
        [X, W, SC, EPS, SQ, SQALL, EX, RS, XR, O],
        rt_c,
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=True
        ),
        [],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(2)],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(0xD07, T, tuple(segs), tuple(_acc(y)), tuple(_acc(gamma)), tuple(_acc(outs[0])))
    ttnn.generic_op([y, gamma] + outs, prog)
    return outs


def stream4_ok(table, tok):
    """True where ``stream4`` takes the drafter's embedding table and token rows (a replicated row-major table, not the sharded lookup)."""
    return (
        isinstance(table, ttnn.Tensor)
        and table.dtype == ttnn.bfloat16
        and table.layout == ttnn.ROW_MAJOR_LAYOUT
        and int(table.shape[-1]) == 5120
        and tok.dtype == ttnn.uint32
        and tok.layout == ttnn.ROW_MAJOR_LAYOUT
        and int(tok.shape[0]) <= 32
    )


def stream4(table, tok, flush_denorm=True):
    """DSV41_DRAFT_STREAM4=1: the drafter's input streams in one program. table: bf16 ROW_MAJOR [V, 5120] (the replicated embedding),
    tok: uint32 ROW_MAJOR [T, 1] -> x fp32 TILE [T,1,4,5120] DRAM, what to_layout(concat([e] * 4, dim=2), TILE, fp32) of e = embedding(tok)
    gives (rows 0..3 of every tile = the row, rows 4..31 = 0, every zero +0.0). Replaces embedding + concat + tilize. flush_denorm: write
    +0.0 for a bf16 denormal too, as the stock tilize does (one-chip test stream4: a denormal and a -0.0 column both come out +0.0).
    """
    io, prog, out = stream4_desc(table, tok, flush_denorm)
    ttnn.generic_op(io, prog)
    return out


def stream4_desc(table, tok, flush_denorm=True, row0=0, rows=None):
    """stream4 as (io tensors, ProgramDescriptor, x) without running it, on grid rows row0 .. row0 + rows - 1 (default: the whole grid,
    the stock placement); fewer cores take more column tiles each (the same per-tile writes)."""
    assert table.dtype == ttnn.bfloat16 and table.layout == ttnn.ROW_MAJOR_LAYOUT and int(table.shape[-1]) == 5120
    assert tok.dtype == ttnn.uint32 and tok.layout == ttnn.ROW_MAJOR_LAYOUT
    T = int(tok.shape[0])
    assert 1 <= T <= 32
    NCT = 160
    mesh = table.device()
    grid = mesh.compute_with_storage_grid_size()
    rows = int(grid.y) - row0 if rows is None else rows
    allc = [(cx, cy) for cy in range(row0, row0 + rows) for cx in range(grid.x)]
    assert len(allc) >= T
    cpr = min(len(allc) // T, NCT)
    nc = -(-NCT // cpr)
    cpr = -(-NCT // nc)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([T, 1, 4, 5120]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cores = allc[: T * cpr]
    rt = ttnn.RuntimeArgs()
    for t in range(T):
        for k in range(cpr):
            cx, cy = cores[t * cpr + k]
            c0 = k * nc
            rt[cx][cy] = [t, c0, min(nc, NCT - c0)]
    pb, epp = _rm_pages(tok)
    CB = 0
    ct = [CB, NCT, pb, epp, int(table.buffer_page_size()), nc, int(flush_denorm)] + _acc(tok) + _acc(table) + _acc(out)
    core_set = _crs(cores)
    kern = _kernel(
        f"{KDIR}/stream4.cpp",
        core_set,
        ct,
        rt,
        ttnn.WriterConfigDescriptor(),
        [tok.buffer_address(), table.buffer_address(), out.buffer_address()],
    )
    size = nc * 4096 + -(-pb // 64) * 64 + nc * 64
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, size, ttnn.float32)])
    prog.custom_program_hash = _hash(0xD08, T, tuple(ct), *((("rows", row0, rows),) if row0 else ()))
    return [tok, table, out], prog, out


def stream4_rows(rows, flush_denorm=True):
    """``stream4`` of rows that are already looked up: rows bf16 ROW_MAJOR [T,1,1,5120] (e.g. the sharded lookup + all-gather) -> x fp32
    TILE [T,1,4,5120], what to_layout(concat([rows] * 4, dim=2), TILE, fp32) gives (the stream4 kernel reading row t of ``rows``).
    """
    assert rows.dtype == ttnn.bfloat16 and rows.layout == ttnn.ROW_MAJOR_LAYOUT and int(rows.shape[-1]) == 5120
    T = int(rows.shape[0])
    assert 1 <= T <= 32 and int(rows.shape[1]) * int(rows.shape[2]) == 1
    NCT = 160
    mesh = rows.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    cpr = min(len(allc) // T, NCT)
    nc = -(-NCT // cpr)
    cpr = -(-NCT // nc)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([T, 1, 4, 5120]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    cores = allc[: T * cpr]
    rt = ttnn.RuntimeArgs()
    for t in range(T):
        for k in range(cpr):
            cx, cy = cores[t * cpr + k]
            c0 = k * nc
            rt[cx][cy] = [t, c0, min(nc, NCT - c0)]
    pb, epp = 64, 1
    CB = 0
    ct = [CB, NCT, pb, epp, int(rows.buffer_page_size()), nc, int(flush_denorm)] + _acc(rows) + _acc(rows) + _acc(out)
    core_set = _crs(cores)
    kern = _kernel(
        f"{KDIR}/stream4.cpp",
        core_set,
        ct,
        rt,
        ttnn.WriterConfigDescriptor(),
        [rows.buffer_address(), rows.buffer_address(), out.buffer_address()],
        defines=[("S4_ROWS", "1")],
    )
    size = nc * 4096 + -(-pb // 64) * 64 + nc * 64
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, size, ttnn.float32)])
    prog.custom_program_hash = _hash(0xD0B, T, tuple(ct))
    ttnn.generic_op([rows, out], prog)
    return out


def madd_ok(lrm, bias, U):
    """True where ``madd_argpack`` takes the markov step's operands (untilized fp32 head logits, fp32 TILE bias of U <= 16 rows, interleaved)."""
    return (
        1 <= U <= 16
        and lrm.dtype == ttnn.float32
        and lrm.layout == ttnn.ROW_MAJOR_LAYOUT
        and bias.dtype == ttnn.float32
        and bias.layout == ttnn.TILE_LAYOUT
        and not lrm.memory_config().is_sharded()
        and not bias.memory_config().is_sharded()
        and int(lrm.shape[3]) % 32 == 0
        and int(lrm.buffer_page_size()) == 4 * int(lrm.shape[3])
    )


def madd_argpack(lrm, row0, bias, max_cores_per_row=64, dbg=None):
    """DSV41_DRAFT_MADD=1: ``argpack(add(slice(lrm, rows row0 .. row0 + U), to_layout(bias, ROW_MAJOR)))`` as ONE program. lrm: fp32 ROW_MAJOR
    [1,1,R,V] (the untilized head logits), bias: fp32 TILE [1,1,U,V] (the markov bias matmul) -> the argpack pair tile [1,1,U,64] fp32. The sum
    is computed with ttnn.add's fp32 LLK sequence (draft_kernels/madd_compute.cpp), the scan and the pair tile are argpack's. dbg (tests): fp32
    ROW_MAJOR [1,1,U,V] DRAM that receives the sums."""
    U, V = int(bias.shape[2]), int(lrm.shape[3])
    assert madd_ok(lrm, bias, U) and int(bias.shape[3]) == V
    mesh = lrm.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    C = max(1, min(max_cores_per_row, len(allc) // U))
    L = -(-(-(-V // C)) // 32) * 32  # a multiple of 32 columns: whole bias tiles, 128 B aligned DRAM reads
    C = -(-V // L)
    assert L <= 1024, L  # one staged fp32 "tile" per core
    cores = allc[: U * C]
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, U, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for u in range(U):
        rx, ry = cores[u * C]
        red = mesh.worker_core_from_logical_core(ttnn.CoreCoord(rx, ry))
        for c in range(C):
            cx, cy = cores[u * C + c]
            e0 = c * L
            n = min(L, V - e0)
            rt_r[cx][cy] = [row0 + u, u, e0, n]
            rt_w[cx][cy] = [u, c, e0, n, red.x, red.y]
    CA, CBB, CS, CPART, COUT = 0, 1, 2, 3, 4
    f32 = ttnn.float32
    cbs = [
        _cb(core_set, CA, 1, 4096, f32),
        _cb(core_set, CBB, 1, 4096, f32),
        _cb(core_set, CS, 1, 4096, f32),
        _cb(core_set, CPART, 1, C * 16, f32),
        _cb(core_set, COUT, 1, 4096, f32),
    ]
    common = [lrm.buffer_address(), bias.buffer_address(), out.buffer_address()]
    if dbg is not None:
        common += [dbg.buffer_address(), int(dbg.buffer_page_size())]
    reader = _kernel(
        f"{KDIR}/madd_reader.cpp",
        core_set,
        [CA, CBB, V * 4] + _acc(lrm) + _acc(bias),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        common,
    )
    writer = _kernel(
        f"{KDIR}/madd_writer.cpp",
        core_set,
        [CS, CPART, COUT, C, U, int(dbg is not None)] + _acc(out) + _acc(dbg if dbg is not None else out),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        common,
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CA] = modes[CBB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = _kernel(f"{KDIR}/madd_compute.cpp", core_set, [CA, CBB, CS], ttnn.RuntimeArgs(), cc, [])
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0xD09, U, V, C, L, row0, dbg is not None, tuple(_acc(lrm)), tuple(_acc(bias)), tuple(_acc(out))
    )
    ttnn.generic_op([lrm, bias, out] + ([dbg] if dbg is not None else []), prog)
    return out


def router_pre_ok(logits, zero, bias):
    """True where ``router_pre`` takes the drafter gate's operands: fp32 TILE interleaved logits of <= 32 rows, fp32 TILE [1,1,1,E] rows."""
    t = (logits, zero, bias)
    return (
        all(x.dtype == ttnn.float32 and x.layout == ttnn.TILE_LAYOUT and not x.memory_config().is_sharded() for x in t)
        and int(logits.shape[2]) <= 32
        and int(logits.shape[3]) % 32 == 0
        and tuple(zero.shape) == tuple(bias.shape) == (1, 1, 1, int(logits.shape[3]))
    )


def router_pre(logits, zero, bias, beta=1.0, threshold=20.0):
    """DSV41_DRAFT_ROUTER_PRE=1: ``score = add(logits, zero, input_tensor_a_activations=[softplus(beta, threshold), sqrt])`` and
    ``rank = add(score, bias)`` as ONE program (one core per tile; draft_kernels/rp_compute.cpp runs the stock programs' LLK calls).
    logits: fp32 TILE [1,1,T,E] (the gate matmul), zero / bias: fp32 TILE [1,1,1,E] -> (score, rank) fp32 TILE in the logits' memory config.
    """
    io, prog, out = router_pre_desc(logits, zero, bias, beta, threshold)
    ttnn.generic_op(io, prog)
    return out


def router_pre_desc(logits, zero, bias, beta=1.0, threshold=20.0, core_base=0):
    """router_pre as (io tensors, ProgramDescriptor, (score, rank)) without running it; ``core_base``: index of its first core."""
    import struct

    assert router_pre_ok(logits, zero, bias)
    mesh = logits.device()
    E = int(logits.shape[3])
    Et = E // 32
    shape = ttnn.Shape([int(d) for d in logits.shape])
    mc = logits.memory_config()
    score = ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, mc)
    rank = ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, mesh, mc)
    grid = mesh.compute_with_storage_grid_size()
    cores = [((core_base + t) % grid.x, (core_base + t) // grid.x) for t in range(Et)]
    core_set = _crs(cores)
    rt_r, rt_w = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for t, (cx, cy) in enumerate(cores):
        rt_r[cx][cy] = [t, t]
        rt_w[cx][cy] = [t]
    CL, CZ, CB_, CS, CR = 0, 1, 2, 3, 4
    f32 = ttnn.float32
    cbs = [_cb(core_set, i, 1, 4096, f32) for i in (CL, CZ, CB_, CS, CR)]
    fb = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]  # noqa: E731
    reader = _kernel(
        f"{KDIR}/rp_reader.cpp",
        core_set,
        [CL, CZ, CB_] + _acc(logits) + _acc(zero) + _acc(bias),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        [logits.buffer_address(), zero.buffer_address(), bias.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/rp_writer.cpp",
        core_set,
        [CS, CR] + _acc(score) + _acc(rank),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        [score.buffer_address(), rank.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CL] = modes[CZ] = modes[CB_] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = _kernel(
        f"{KDIR}/rp_compute.cpp",
        core_set,
        [CL, CZ, CB_, CS, CR, fb(beta), fb(1.0 / beta), fb(threshold)],
        ttnn.RuntimeArgs(),
        cc,
        [],
        defines=[("INP_FLOAT32", "1")],  # binary_ng's define for fp32 operands: selects the fp32 softplus
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0xD0A,
        E,
        beta,
        threshold,
        tuple(_acc(logits)),
        tuple(_acc(zero)),
        tuple(_acc(bias)),
        tuple(_acc(score)),
        *((("base", core_base),) if core_base else ()),
    )
    return [logits, zero, bias, score, rank], prog, (score, rank)


def conf_quant_ok(conf, R):
    """True where ``conf_quant`` takes the confidence logits: fp32 TILE interleaved [1,1,>=R,32] with R <= 32 rows."""
    return (
        conf.dtype == ttnn.float32
        and conf.layout == ttnn.TILE_LAYOUT
        and not conf.memory_config().is_sharded()
        and 1 <= R <= 32
        and int(conf.shape[2]) >= R
        and int(conf.shape[3]) == 32
    )


def conf_quant(conf, R, scale=65535.0):
    """DSV41_DRAFT_CONFQ=1: ``DSparkDrafter._conf_quant`` (slice column 0 of rows < R, sigmoid, multiply by 65535, untilize, typecast to uint32,
    reshape to [1, R]) as ONE single-core program -> uint32 ROW_MAJOR [1, R] in DRAM."""
    import struct

    assert conf_quant_ok(conf, R)
    mesh = conf.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, R]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    core_set = _crs([(0, 0)])
    CI, CS, CO, CR = 0, 1, 2, 3
    cbs = [
        _cb(core_set, CI, 1, 4096, ttnn.float32),
        _cb(core_set, CS, 1, 4096, ttnn.float32),
        _cb(core_set, CO, 1, 4096, ttnn.uint32),
        _cb(core_set, CR, 1, 128, ttnn.uint32),
    ]
    sbits = struct.unpack("<I", struct.pack("<f", scale))[0]
    reader = _kernel(
        f"{KDIR}/cq_reader.cpp",
        core_set,
        [CI, CS, sbits] + _acc(conf),
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [conf.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/cq_writer.cpp",
        core_set,
        [CO, CR, R] + _acc(out),
        ttnn.RuntimeArgs(),
        ttnn.WriterConfigDescriptor(),
        [out.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CI] = modes[CS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_UINT32 = 0, 24  # tt::DataFormat
    compute = _kernel(
        f"{KDIR}/cq_compute.cpp", core_set, [CI, CS, CO, DF_FLOAT32, DF_UINT32], ttnn.RuntimeArgs(), cc, []
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD0B, R, sbits, tuple(_acc(conf)), tuple(_acc(out)))
    ttnn.generic_op([conf, out], prog)
    return out


def head_argpack_ok(logits):
    """True where ``argtile`` takes the verify logits: fp32 TILE interleaved [1,1,T,V], one tile row (T <= 32), V % 32 == 0."""
    return (
        logits.dtype == ttnn.float32
        and logits.layout == ttnn.TILE_LAYOUT
        and not logits.memory_config().is_sharded()
        and len(logits.shape) == 4
        and int(logits.shape[0]) == 1
        and int(logits.shape[1]) == 1
        and 1 <= int(logits.shape[2]) <= 32
        and int(logits.shape[3]) % 32 == 0
    )


def argtile(lg):
    """DSV41_HEAD_ARGPACK=1: lg fp32 TILE [1,1,T,V] (this mesh column's verify logits) -> fp32 TILE [1,1,T,64] DRAM, row u = [max_u, 0 x 31,
    float(argmax_u), 0 x 31], rows >= T zero (the tile-pair layout ``pair_tok`` reads after the all-gather). Each core scans a run of
    tile columns of every row; see draft_kernels/argtile.cpp for the order policy."""
    T, V = int(lg.shape[2]), int(lg.shape[3])
    NT = V // 32
    mesh = lg.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-NT // len(allc))
    C = -(-NT // tpc)
    assert T <= C
    cores = allc[:C]
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt = ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [c, j0, min(tpc, NT - j0)]
    red = []
    for cx, cy in cores[:T]:
        p = mesh.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        red += [p.x, p.y]
    CIN, CPART, COUT = 0, 1, 2
    f32 = ttnn.float32
    cbs = [
        _cb(core_set, CIN, 1, tpc * 4096, f32),
        _cb(core_set, CPART, 1, C * 16, f32),
        _cb(core_set, COUT, 1, 4096, f32),
    ]
    NR = 2  # both data-movement RISCs scan (rows split by parity)
    kerns = [
        _kernel(
            f"{KDIR}/argtile.cpp",
            core_set,
            [CIN, CPART, COUT, C, T, NR, p] + _acc(lg) + _acc(out),
            rt,
            ttnn.ReaderConfigDescriptor() if p == 0 else ttnn.WriterConfigDescriptor(),
            [lg.buffer_address(), out.buffer_address()] + red,
        )
        for p in range(NR)
    ]
    prog = ttnn.ProgramDescriptor(
        kernels=kerns, semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)], cbs=cbs
    )
    prog.custom_program_hash = _hash(0xD0C, T, V, C, tpc, NR, tuple(_acc(lg)), tuple(_acc(out)))
    ttnn.generic_op([lg, out], prog)
    return out


def pair_tok(pair, shard):
    """pair: fp32 TILE [1,1,T,64*cols] (the all-gathered ``argtile`` outputs of the cols mesh columns) -> tokens uint32 ROW_MAJOR [T,1] DRAM,
    col * shard + local index of the first column holding the row maximum (draft_kernels/pair_tok.cpp)."""
    T, W = int(pair.shape[2]), int(pair.shape[3])
    cols = W // 64
    assert 1 <= T <= 32 and W % 64 == 0 and pair.dtype == ttnn.float32 and pair.layout == ttnn.TILE_LAYOUT
    mesh = pair.device()
    grid = mesh.compute_with_storage_grid_size()
    cores = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)][:T]
    core_set = _crs(cores)
    tok = ttnn.allocate_tensor_on_device(
        ttnn.Shape([T, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt = ttnn.RuntimeArgs()
    for u, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [u]
    cbs = [_cb(core_set, 0, 1, 64 * 2 * cols + 64, ttnn.float32)]
    kern = _kernel(
        f"{KDIR}/pair_tok.cpp",
        core_set,
        [0, int(shard), cols] + _acc(pair) + _acc(tok),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [pair.buffer_address(), tok.buffer_address()],
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD0D, T, W, int(shard), tuple(_acc(pair)), tuple(_acc(tok)))
    ttnn.generic_op([pair, tok], prog)
    return tok


def samp_finish_ok(drawn, params, base, a_in, T):
    """True where ``samp_finish`` takes the sampler tail's tensors: drawn uint32 / int32 row-major (>= T elements, whole rows per page),
    params fp32 TILE [1,1,T,32] (one tile row), base / a_in uint32 row-major [T,1], all interleaved, 1 <= T <= 32."""
    rm4 = lambda t, dts: (  # noqa: E731
        t.layout == ttnn.ROW_MAJOR_LAYOUT and not t.memory_config().is_sharded() and t.dtype in dts
    )
    if not (1 <= T <= 32 and rm4(drawn, (ttnn.uint32, ttnn.int32))):
        return False
    if not (rm4(base, (ttnn.uint32,)) and rm4(a_in, (ttnn.uint32,))):
        return False
    if tuple(int(d) for d in base.shape) != (T, 1) or tuple(int(d) for d in a_in.shape) != (T, 1):
        return False
    if math.prod(int(d) for d in drawn.shape) < T:
        return False
    return (
        params.dtype == ttnn.float32
        and params.layout == ttnn.TILE_LAYOUT
        and not params.memory_config().is_sharded()
        and [int(d) for d in params.shape][-2:] == [T, 32]
        and math.prod([int(d) for d in params.shape][:-2]) == 1
    )


def samp_finish(drawn, params, base, a_in, T):
    """DSV41_SAMP_FIN=1: the shared sampler's tail of trace S (``SharedSamplerAdapter.run`` after ``TTSampling.forward``: slot slice, typecasts,
    to_layouts, the greedy / drawn blend and the copy into ``a_in``) as one single-core program (draft_kernels/samp_fin.cpp) that writes
    ``a_in`` in place: a_in[r] = base[r] where params[r, 4] == 1.0 (greedy row), else drawn[r]. The adapter's greedy column only holds 0.0 / 1.0
    and every id is below 2^24, where the stock fp32 blend is that selection bit for bit."""
    assert samp_finish_ok(drawn, params, base, a_in, T)
    mesh = drawn.device()
    pb, W = _rm_pages(drawn)
    slot = max(64, -(-max(pb, int(base.buffer_aligned_page_size()), int(a_in.buffer_aligned_page_size())) // 64) * 64)
    ndp = -(-T // W)
    core_set = _crs([(0, 0)])
    ct = [0, T, W, pb, slot] + _acc(drawn) + _acc(params) + _acc(base) + _acc(a_in)
    kern = _kernel(
        f"{KDIR}/samp_fin.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [drawn.buffer_address(), params.buffer_address(), base.buffer_address(), a_in.buffer_address()],
    )
    cbs = [_cb(core_set, 0, 1, ndp * slot + T * 64 + 2 * T * slot, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD10, tuple(ct))
    ttnn.generic_op([drawn, params, base, a_in], prog)
    return a_in


def _rm4_ok(t, n):
    """t: a 4-byte row-major interleaved tensor of n elements in page order (pages of whole rows)."""
    if t.layout != ttnn.ROW_MAJOR_LAYOUT or t.memory_config().is_sharded() or t.dtype not in (ttnn.uint32, ttnn.int32):
        return False
    pb, epp = _rm_pages(t)
    return math.prod(int(d) for d in t.shape) == n and n % epp == 0


def accept_ok(a, tokens, pos, force, cap, U, n):
    """True where ``accept_glue`` takes the round's tensors: a / tokens / pos 4-byte row-major with U n elements, force / cap fp32 TILE with one
    tile of U <= 16 rows, n > 1."""
    T = U * n
    tile1 = lambda t: (  # noqa: E731
        t is None
        or (
            t.dtype == ttnn.float32
            and t.layout == ttnn.TILE_LAYOUT
            and not t.memory_config().is_sharded()
            and tuple(int(d) for d in t.shape) == (U, 1)
        )
    )
    return (
        n > 1
        and U <= 16
        and T <= 32
        and _rm4_ok(a, T)
        and _rm4_ok(tokens, T)
        and _rm4_ok(pos, T)
        and force is not None
        and tile1(force)
        and tile1(cap)
    )


def accept_glue(a, tokens, pos, force, cap, U, n, keff=None):
    """DSV41_SPEC_ACCEPT_FUSE=1: the spec round's accept step as one single-core program (draft_kernels/accept_glue.cpp). a: verify tokens [T,1]
    uint32, tokens: the round's input tokens [T,1] uint32, pos: positions (int32, T elements), force / cap: fp32 TILE [U,1] (cap None: no cap),
    keff: int or None -> (idx3 uint32 [U,1,1024], m uint32 [U,1], t uint32 [U,1], f int32 [U,1]), row-major DRAM: what the stock chain hands
    to commit (COMMIT_GATHER index), the pack, draft_full and write_main_full."""
    T = U * n
    mesh = a.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    alloc = lambda shape, dt: ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, dram
    )  # noqa: E731
    idx3 = alloc([U, 1, 1024], ttnn.uint32)
    m_u32, t_u32, f_i32 = alloc([U, 1], ttnn.uint32), alloc([U, 1], ttnn.uint32), alloc([U, 1], ttnn.int32)
    epp = [_rm_pages(t)[1] for t in (a, tokens, pos)]
    slot = max(int(t.buffer_aligned_page_size()) for t in (a, tokens, pos))
    slot = -(-slot // 64) * 64
    core_set = _crs([(0, 0)])
    has_cap = cap is not None
    ca = cap if has_cap else force
    ct = [0, U, n, int(keff or 0), int(has_cap)] + epp + [slot]
    io = [a, tokens, pos, force, ca, idx3, m_u32, t_u32, f_i32]
    for t in io:
        ct += _acc(t)
    kern = _kernel(
        f"{KDIR}/accept_glue.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    cbs = [_cb(core_set, 0, 1, 3 * T * slot + 2048 + 3 * U * 64 + 1024, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD0E, tuple(ct))
    ttnn.generic_op(io[:4] + ([cap] if has_cap else []) + io[5:], prog)
    return idx3, m_u32, t_u32, f_i32


def ctrl_split_ok(ctrl, T):
    """True where ``ctrl_split`` takes the packed control rows: int32 ROW_MAJOR interleaved [>= T, >= 2], one row per page, T <= 64."""
    return (
        ctrl is not None
        and ctrl.dtype == ttnn.int32
        and ctrl.layout == ttnn.ROW_MAJOR_LAYOUT
        and not ctrl.memory_config().is_sharded()
        and len(ctrl.shape) == 2
        and int(ctrl.shape[0]) >= T
        and int(ctrl.shape[1]) >= 2
        and _rm_pages(ctrl)[1] == int(ctrl.shape[1])
        and 0 < T <= 64
    )


def ctrl_split(ctrl, T):
    """DSV41_CTRL_SPLIT=1: the round's tokens and positions from ctrl as ONE single-core program (draft_kernels/ctrl_split.cpp) instead of
    slice + typecast and slice + reshape -> (tokens uint32 [T,1], pos int32 [T]) ROW_MAJOR DRAM, the tensors the stock pair returns.
    """
    mesh = ctrl.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    tok = ttnn.allocate_tensor_on_device(ttnn.Shape([T, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    pos = ttnn.allocate_tensor_on_device(ttnn.Shape([T]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    cslot = -(-int(ctrl.buffer_aligned_page_size()) // 64) * 64
    core_set = _crs([(0, 0)])
    ct = [0, T, cslot]
    io = [ctrl, tok, pos]
    for t in io:
        ct += _acc(t)
    kern = _kernel(
        f"{KDIR}/ctrl_split.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    cbs = [_cb(core_set, 0, 1, T * cslot + T * 64 + 256, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD16, tuple(ct))
    ttnn.generic_op(io, prog)
    return tok, pos


def pack2_ok(drafts, cq):
    """True where ``pack2`` takes trace B2's drafts [N, 1] and conf_q [1, N] (uint32 row-major interleaved, conf_q one page)"""
    try:
        N = int(drafts.shape[0])
        return (
            drafts.dtype == ttnn.uint32
            and cq.dtype == ttnn.uint32
            and drafts.layout == ttnn.ROW_MAJOR_LAYOUT
            and cq.layout == ttnn.ROW_MAJOR_LAYOUT
            and len(drafts.shape) == 2
            and int(drafts.shape[1]) == 1
            and tuple(int(v) for v in cq.shape) == (1, N)
            and int(cq.buffer_page_size()) == 4 * N
            and not drafts.memory_config().is_sharded()
            and not cq.memory_config().is_sharded()
        )
    except Exception:  # noqa: BLE001 (anything unexpected: the stock reshape + concat)
        return False


def pack2(drafts, cq):
    """DSV41_FZD_PACK: concat([reshape(drafts, [1, N]), cq], dim=1) as ONE single-core program (draft_kernels/pack2.cpp) -> uint32 [1, 2N]
    ROW_MAJOR DRAM, the bytes of the stock pair."""
    mesh = drafts.device()
    N = int(drafts.shape[0])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 2 * N]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    _, epp = _rm_pages(drafts)
    dslot = -(-int(drafts.buffer_aligned_page_size()) // 64) * 64
    qslot = -(-int(cq.buffer_aligned_page_size()) // 64) * 64
    nd = -(-N // epp)
    core_set = _crs([(0, 0)])
    ct = [0, N, epp, dslot, qslot]
    io = [drafts, cq, out]
    for t in io:
        ct += _acc(t)
    kern = _kernel(
        f"{KDIR}/pack2.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.WriterConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    cbs = [_cb(core_set, 0, 1, nd * dslot + qslot + -(-8 * N // 64) * 64, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD1C, tuple(ct))
    ttnn.generic_op(io, prog)
    return out


def b1_ok(a, ctrl, force, cap, U, n, t_keep=None, f_keep=None):
    """True where ``b1_glue`` takes the split tail's trace-B1 operands: accept_ok's a / force / cap, ctrl int32 ROW_MAJOR interleaved [>= U n, >= 2]
    with one row per page, and (when given) the persistent t_keep uint32 / f_keep int32 ROW_MAJOR [U,1]."""
    T = U * n
    keep = lambda t, dt: t is None or (  # noqa: E731
        t.dtype == dt
        and t.layout == ttnn.ROW_MAJOR_LAYOUT
        and not t.memory_config().is_sharded()
        and tuple(int(d) for d in t.shape) == (U, 1)
        and _rm_pages(t)[1] == 1
    )
    return (
        ctrl is not None
        and ctrl.dtype == ttnn.int32
        and ctrl.layout == ttnn.ROW_MAJOR_LAYOUT
        and not ctrl.memory_config().is_sharded()
        and len(ctrl.shape) == 2
        and int(ctrl.shape[0]) >= T
        and int(ctrl.shape[1]) >= 2
        and _rm_pages(ctrl)[1] == int(ctrl.shape[1])
        and _rm4_ok(a, T)
        and T + U <= 64
        and keep(t_keep, ttnn.uint32)
        and keep(f_keep, ttnn.int32)
        and accept_ok(a, a, a, force, cap, U, n)
    )


def b1_keep_alloc(mesh, U):
    """The persistent [U,1] t_keep (uint32) / f_keep (int32) ROW_MAJOR DRAM buffers of the split tail (same spec as the stock clones)."""
    mk = lambda dt: ttnn.allocate_tensor_on_device(  # noqa: E731
        ttnn.Shape([U, 1]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    return mk(ttnn.uint32), mk(ttnn.int32)


def b1_glue(a, ctrl, force, cap, U, n, keff, t_keep, f_keep):
    """DSV41_SPLIT_B1FUSE=1: trace B1 of the split tail after the verify, as ONE single-core program (draft_kernels/b1_glue.cpp): the round's
    tokens / positions read from ctrl (no slice / typecast / reshape), accept_glue's accept step, t_keep / f_keep written in place (no copies),
    pack1 = [a | m] written directly (no reshapes + concat). -> (idx3 uint32 [U,1,1024], pack1 uint32 [1, U n + U]) ROW_MAJOR DRAM.
    """
    T = U * n
    mesh = a.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    idx3 = ttnn.allocate_tensor_on_device(ttnn.Shape([U, 1, 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    pack1 = ttnn.allocate_tensor_on_device(ttnn.Shape([1, T + U]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    up64 = lambda b: -(-int(b) // 64) * 64  # noqa: E731
    slot, cslot = up64(a.buffer_aligned_page_size()), up64(ctrl.buffer_aligned_page_size())
    core_set = _crs([(0, 0)])
    has_cap = cap is not None
    ca = cap if has_cap else force
    ct = [0, U, n, int(keff or 0), int(has_cap), _rm_pages(a)[1], slot, cslot]
    io = [a, ctrl, force, ca, idx3, pack1, t_keep, f_keep]
    for t in io:
        ct += _acc(t)
    kern = _kernel(
        f"{KDIR}/b1_glue.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    cbs = [_cb(core_set, 0, 1, T * slot + T * cslot + 2048 + 2 * U * 64 + 256 + 1024, ttnn.uint32)]
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD15, tuple(ct))
    ttnn.generic_op(io[:3] + ([cap] if has_cap else []) + io[4:], prog)
    return idx3, pack1


def head_norm_ok(x, ms, w, ms_rows=None):
    """True where ``head_norm_apply`` takes the verify head's norm operands: x fp32 TILE [1,1,T,D] (T <= 32, D a multiple of 32), ms fp32 TILE
    [1,1,T,1] (or [1,1,ms_rows,1]: the mean of the full tile, DSV41_HEAD_MEANPAD; the kernel reads ms as one tile either way), w fp32 TILE
    [1,1,1,D], all interleaved."""
    tile32 = (
        lambda t: t.dtype == ttnn.float32 and t.layout == ttnn.TILE_LAYOUT and not t.memory_config().is_sharded()
    )  # noqa: E731
    T, D = int(x.shape[2]), int(x.shape[3])
    return (
        tile32(x)
        and tile32(ms)
        and tile32(w)
        and T <= 32
        and D % 32 == 0
        and int(ms.shape[2]) == (T if ms_rows is None else ms_rows)
        and int(ms.shape[3]) == 1
        and int(w.shape[3]) == D
    )


def head_norm_apply(x, ms, w_rows, eps, max_cores=80):
    """DSV41_HEAD_NORMAPPLY=1: typecast(x * rsqrt(ms + eps) * w, bf16) of DSV41DeviceHead.forward as one program (draft_kernels/hn_*.cpp).
    x fp32 [1,1,T,D], ms fp32 [1,1,T,1] (the mean square), w_rows fp32 [1,1,32,D] (the norm weight in every row: binary_ng's ROW_B fill),
    eps float -> bf16 TILE [1,1,T,D] DRAM."""
    T, D = int(x.shape[2]), int(x.shape[3])
    nt_all = D // 32
    mesh = x.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-nt_all // min(max_cores, len(allc)))
    C = -(-nt_all // tpc)
    cores = allc[:C]
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [j0, min(tpc, nt_all - j0)]
        crt[cx][cy] = [min(tpc, nt_all - j0)]
    MS, EPS, R, RB, X, W, O = range(7)
    f32 = ttnn.float32
    cbs = [_cb(core_set, i, 1, 4096, f32) for i in (MS, EPS, R, RB)]
    cbs += [
        _cb(core_set, X, tpc, 4096, f32),
        _cb(core_set, W, tpc, 4096, f32),
        _cb(core_set, O, 2, 2048, ttnn.bfloat16),
    ]
    fb = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    reader = _kernel(
        f"{KDIR}/hn_reader.cpp",
        core_set,
        [MS, EPS, R, RB, X, W, fb] + _acc(ms) + _acc(x) + _acc(w_rows),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [ms.buffer_address(), x.buffer_address(), w_rows.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/hn_writer.cpp", core_set, [O] + _acc(out), rt, ttnn.WriterConfigDescriptor(), [out.buffer_address()]
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for i in (MS, EPS, RB, X, W):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_FLOAT16_B = 0, 5  # tt::DataFormat
    compute = _kernel(
        f"{KDIR}/hn_compute.cpp", core_set, [MS, EPS, R, RB, X, W, O, DF_FLOAT32, DF_FLOAT16_B], crt, cc, []
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0xD0F, T, D, C, tpc, fb, tuple(_acc(ms)), tuple(_acc(x)), tuple(_acc(w_rows)), tuple(_acc(out))
    )
    ttnn.generic_op([ms, x, w_rows, out], prog)
    return out


def head_colltail_ok(y):
    """True where ``head_collapse_tail`` takes the verify head's collapse output: fp32 TILE interleaved [T,1,1,D], T <= 32, D a multiple of 32."""
    return (
        y.dtype == ttnn.float32
        and y.layout == ttnn.TILE_LAYOUT
        and not y.memory_config().is_sharded()
        and len(y.shape) == 4
        and int(y.shape[0]) <= 32
        and int(y.shape[1]) == 1
        and int(y.shape[2]) == 1
        and int(y.shape[3]) % 32 == 0
    )


def head_collapse_tail(y, max_cores=80, mid=True, xx_rows=None):
    """DSV41_HEAD_COLLTAIL=1: the reshape [T,1,1,D] -> [1,1,T,D], typecast bf16 -> fp32 round trip and x * x of DSV41DeviceHead.forward as one
    program (draft_kernels/ct_*.cpp). y fp32 TILE [T,1,1,D] -> (x, x * x), both fp32 TILE [1,1,T,D] DRAM (rows >= T zero; xx_rows: see
    head_collapse_fused).
    mid: the bf16 value passes through an L1 tile and SrcA as in the stock bf16 -> fp32 typecast (ct_compute2.cpp); without it the value stays
    in fp32 DST (ct_compute.cpp), which differs from the stock on +-inf / NaN inputs."""
    T, D = int(y.shape[0]), int(y.shape[3])
    nt_all = D // 32
    mesh = y.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-nt_all // min(max_cores, len(allc)))
    C = -(-nt_all // tpc)
    cores = allc[:C]
    core_set = _crs(cores)
    mk = lambda r: ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, r, D]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )  # noqa: E731
    x, xx = mk(T), mk(xx_rows or T)
    rt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [j0, min(tpc, nt_all - j0)]
        crt[cx][cy] = [min(tpc, nt_all - j0)]
    IN, X, XX, MID = 0, 1, 2, 3
    f32 = ttnn.float32
    cbs = [_cb(core_set, IN, 2, 4096, f32), _cb(core_set, X, 2, 4096, f32), _cb(core_set, XX, 2, 4096, f32)]
    if mid:
        cbs.append(_cb(core_set, MID, 2, 2048, ttnn.bfloat16))
    reader = _kernel(
        f"{KDIR}/ct_reader.cpp",
        core_set,
        [IN, T, nt_all, 1] + _acc(y),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [y.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/ct_writer.cpp",
        core_set,
        [X, XX] + _acc(x) + _acc(xx),
        rt,
        ttnn.WriterConfigDescriptor(),
        [x.buffer_address(), xx.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_FLOAT16_B = 0, 5  # tt::DataFormat
    if mid:
        compute = _kernel(f"{KDIR}/ct_compute2.cpp", core_set, [IN, X, XX, DF_FLOAT32, DF_FLOAT16_B, MID], crt, cc, [])
    else:
        compute = _kernel(f"{KDIR}/ct_compute.cpp", core_set, [IN, X, XX, DF_FLOAT32, DF_FLOAT16_B], crt, cc, [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD10, T, D, C, tpc, bool(mid), tuple(_acc(y)), tuple(_acc(x)), tuple(_acc(xx)))
    ttnn.generic_op([y, x, xx], prog)
    return x, xx


def head_collfuse_ok(pre, streams):
    """True where ``head_collapse_fused`` takes the verify head's collapse inputs: pre fp32 TILE interleaved [T,1,1,4], streams fp32 TILE
    interleaved [T,1,4,D], T <= 24, D a multiple of 32."""
    ok = (
        lambda t: t.dtype == ttnn.float32
        and t.layout == ttnn.TILE_LAYOUT
        and not t.memory_config().is_sharded()
        and len(t.shape) == 4
    )  # noqa: E731
    return (
        ok(pre)
        and ok(streams)
        and int(pre.shape[0]) == int(streams.shape[0]) <= 24
        and tuple(int(pre.shape[i]) for i in (1, 2, 3)) == (1, 1, 4)
        and int(streams.shape[1]) == 1
        and int(streams.shape[2]) == 4
        and int(streams.shape[3]) % 32 == 0
    )


def head_collapse_fused(pre, streams, max_cores=80, xx_rows=None):
    """DSV41_HEAD_COLLFUSE=1: the hc_pre collapse matmul (pre [T,1,1,4] @ streams [T,1,4,D], HiFi4 / fp32 DST) and the head_collapse_tail
    steps (reshape, bf16 round trip through SrcA, square) as one program (draft_kernels/hc_*.cpp). Each collapse tile is the stock matmul of the
    same two tiles (one K tile; row 0 of pre gets the stock reader's zeroed K padding), so the result does not depend on the core layout.
    -> (x, x * x), fp32 TILE [1,1,T,D] DRAM (rows >= T zero). xx_rows (DSV41_HEAD_MEANPAD): x * x gets the logical shape [1,1,xx_rows,D] over
    the same tile pages (the same program and bytes; its rows >= T are the zeros the writer puts there), so ttnn.mean needs no clone +
    fill_implicit_tile_padding of a T-row tensor first."""
    T, D = int(streams.shape[0]), int(streams.shape[3])
    nt_all = D // 32
    mesh = streams.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-nt_all // min(max_cores, len(allc)))
    C = -(-nt_all // tpc)
    cores = allc[:C]
    core_set = _crs(cores)
    mk = lambda r: ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, r, D]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )  # noqa: E731
    x, xx = mk(T), mk(xx_rows or T)
    rt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [j0, min(tpc, nt_all - j0)]
        crt[cx][cy] = [min(tpc, nt_all - j0)]
    PRE, ST, Y, IN, X, XX, MID = 0, 1, 2, 3, 4, 5, 6
    f32 = ttnn.float32
    cbs = [
        _cb(core_set, PRE, T, 4096, f32),
        _cb(core_set, ST, 2 * T, 4096, f32),
        _cb(core_set, Y, 2, 4096, f32),
        _cb(core_set, IN, 2, 4096, f32),
        _cb(core_set, X, 2, 4096, f32),
        _cb(core_set, XX, 2, 4096, f32),
        _cb(core_set, MID, 2, 2048, ttnn.bfloat16),
    ]
    reader = _kernel(
        f"{KDIR}/hc_reader.cpp",
        core_set,
        [PRE, ST, T, nt_all, int(pre.shape[3]) % 32] + _acc(pre) + _acc(streams),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [pre.buffer_address(), streams.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/hc_writer.cpp",
        core_set,
        [Y, IN, X, XX, T] + _acc(x) + _acc(xx),
        rt,
        ttnn.WriterConfigDescriptor(),
        [x.buffer_address(), xx.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_FLOAT16_B = 0, 5  # tt::DataFormat
    compute = _kernel(
        f"{KDIR}/hc_compute.cpp", core_set, [PRE, ST, Y, IN, X, XX, MID, T, DF_FLOAT32, DF_FLOAT16_B], crt, cc, []
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(
        0xD12,
        T,
        D,
        C,
        tpc,
        int(pre.shape[3]) % 32,
        tuple(_acc(pre)),
        tuple(_acc(streams)),
        tuple(_acc(x)),
        tuple(_acc(xx)),
    )
    ttnn.generic_op([pre, streams, x, xx], prog)
    return x, xx


def tap_hidden_ok(x, out=None, ntap=3):
    """True where ``tap_hidden`` takes a tap: x fp32 TILE interleaved [T,1,4,D], T <= 32, D a multiple of 32; out (taps after the first)
    bf16 TILE interleaved [1,1,T,ntap D]."""
    ok = (
        x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and not x.memory_config().is_sharded()
        and len(x.shape) == 4
        and int(x.shape[0]) <= 32
        and int(x.shape[1]) == 1
        and int(x.shape[2]) == 4
        and int(x.shape[3]) % 32 == 0
    )
    if not ok or out is None:
        return ok
    return (
        out.dtype == ttnn.bfloat16
        and out.layout == ttnn.TILE_LAYOUT
        and not out.memory_config().is_sharded()
        and [int(v) for v in out.shape] == [1, 1, int(x.shape[0]), ntap * int(x.shape[3])]
    )


def tap_hidden(x, tap, out=None, ntap=3, max_cores=80):
    """DSV41_SPEC_TAPMEAN=1: hidden tap ``tap`` of SpecDecoder._hidden, i.e. columns [tap D, (tap + 1) D) of
    typecast(concat([reshape(mean(x_i, dim=2), [1,1,T,D]) for each tap], dim=3), bf16), as one program (draft_kernels/tm_*.cpp): the stock fp32
    mean's reduce (SFPU sum + 1/4 post-multiply, the tile padding read as zeros) on the 4 stream rows of each tile, row gather, bf16 typecast.
    x: fp32 TILE [T,1,4,D]; out: the hidden of the earlier taps (None for tap 0: allocated, bf16 TILE [1,1,T,ntap D] DRAM, rows >= T zero once
    every tap is written). -> out."""
    T, D = int(x.shape[0]), int(x.shape[3])
    NT = D // 32
    mesh = x.device()
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, ntap * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-NT // min(max_cores, len(allc)))
    C = -(-NT // tpc)
    cores = allc[:C]
    core_set = _crs(cores)
    rt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [j0, min(tpc, NT - j0)]
        crt[cx][cy] = [min(tpc, NT - j0)]
    IN, SC, Y, G, O = 0, 1, 2, 3, 4
    CAP = 2 * T
    f32 = ttnn.float32
    cbs = [
        _cb(core_set, IN, CAP, 4096, f32),
        _cb(core_set, SC, 1, 4096, f32),
        _cb(core_set, Y, 8, 4096, f32),
        _cb(core_set, G, tpc, 4096, f32),
        _cb(core_set, O, 2, 2048, ttnn.bfloat16),
    ]
    reader = _kernel(
        f"{KDIR}/tm_reader.cpp",
        core_set,
        [IN, SC, T, NT, CAP] + _acc(x),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [x.buffer_address()],
    )
    writer = _kernel(
        f"{KDIR}/tm_writer.cpp",
        core_set,
        [Y, G, O, T, NT, tap] + _acc(out),
        rt,
        ttnn.WriterConfigDescriptor(),
        [out.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    modes[G] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_FLOAT16_B = 0, 5  # tt::DataFormat
    post = struct.unpack("<I", struct.pack("<f", 1.0 / 4))[0]  # the mean's 1 / N (N = the 4 streams), exact
    compute = _kernel(
        f"{KDIR}/tm_compute.cpp", core_set, [IN, SC, Y, G, O, DF_FLOAT32, DF_FLOAT16_B, T, post], crt, cc, []
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD13, T, D, C, tpc, tap, ntap, tuple(_acc(x)), tuple(_acc(out)))
    ttnn.generic_op([x, out], prog)
    return out


def tap_concat_ok(taps):
    """True where ``tap_concat`` takes the hidden taps: fp32 TILE interleaved [T,1,1,D] (the mean over the streams before its reshape), T <= 32,
    D a multiple of 32, every tap the same shape and layout."""
    if not taps:
        return False
    t0 = taps[0]
    ok = lambda t: (  # noqa: E731
        t.dtype == ttnn.float32
        and t.layout == ttnn.TILE_LAYOUT
        and not t.memory_config().is_sharded()
        and len(t.shape) == 4
        and int(t.shape[0]) <= 32
        and int(t.shape[1]) == 1
        and int(t.shape[2]) == 1
        and int(t.shape[3]) % 32 == 0
        and list(t.shape) == list(t0.shape)
        and _acc(t) == _acc(t0)
    )
    return all(ok(t) for t in taps)


def tap_concat(taps, max_cores=120):
    """DSV41_SPEC_TAPCAT=1: typecast(concat([reshape(m, [1,1,T,D]) for m in taps], dim=3), bf16) of SpecDecoder._hidden as one program
    (draft_kernels/ct_reader.cpp, tc_compute.cpp, hn_writer.cpp). taps: fp32 TILE [T,1,1,D] each -> bf16 TILE [1,1,T,len(taps) D] DRAM
    (rows >= T zero)."""
    T, D = int(taps[0].shape[0]), int(taps[0].shape[3])
    NT = D // 32
    nt_all = NT * len(taps)
    mesh = taps[0].device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    tpc = -(-nt_all // min(max_cores, len(allc)))
    C = -(-nt_all // tpc)
    cores = allc[:C]
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, len(taps) * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    rt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        j0 = c * tpc
        rt[cx][cy] = [j0, min(tpc, nt_all - j0)]
        crt[cx][cy] = [min(tpc, nt_all - j0)]
    IN, O = 0, 1
    cbs = [_cb(core_set, IN, 2, 4096, ttnn.float32), _cb(core_set, O, 2, 2048, ttnn.bfloat16)]
    reader = _kernel(
        f"{KDIR}/ct_reader.cpp",
        core_set,
        [IN, T, NT, len(taps)] + _acc(taps[0]),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in taps],
    )
    writer = _kernel(
        f"{KDIR}/hn_writer.cpp", core_set, [O] + _acc(out), rt, ttnn.WriterConfigDescriptor(), [out.buffer_address()]
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[IN] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_FLOAT16_B = 0, 5  # tt::DataFormat
    compute = _kernel(f"{KDIR}/tc_compute.cpp", core_set, [IN, O, DF_FLOAT32, DF_FLOAT16_B], crt, cc, [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD11, T, D, len(taps), C, tpc, tuple(_acc(taps[0])), tuple(_acc(out)))
    ttnn.generic_op(list(taps) + [out], prog)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------------
# DSV41_DRAFT_MCHAIN: the markov chain of the drafter (5 steps of bias matmul + add + argmax + pair select + embedding) as one program per step
# plus the all-gather of its pair tile; see draft_kernels/mstep_*.cpp.


def mchain_ok(lrm, head_m, embed_m, U, R):
    """True where ``markov_step`` takes the drafter's tensors: untilized fp32 head logits [1,1,R,V] (V a multiple of 32), the bf16 TILE
    markov head [1,1,256,V], the bf16 row-major markov embedding [*, 256], all interleaved, 1 <= U <= 16, R <= 32."""
    il = lambda t: not t.memory_config().is_sharded()  # noqa: E731
    V = int(lrm.shape[3])
    return (
        1 <= U <= 16
        and 5 * U <= R <= 32
        and lrm.dtype == ttnn.float32
        and lrm.layout == ttnn.ROW_MAJOR_LAYOUT
        and V % 32 == 0
        and int(lrm.buffer_page_size()) == 4 * V
        and head_m.dtype == ttnn.bfloat16
        and head_m.layout == ttnn.TILE_LAYOUT
        and [int(d) for d in head_m.shape] == [1, 1, 256, V]
        and embed_m.dtype == ttnn.bfloat16
        and embed_m.layout == ttnn.ROW_MAJOR_LAYOUT
        and int(embed_m.shape[-1]) == 256
        and all(il(t) for t in (lrm, head_m, embed_m))
    )


def mchain_alloc(mesh, U, R):
    """(drafts uint32 RM [5U,1], me_all bf16 TILE [1,1,R,256]): the outputs the steps write into (row i U + u of each)."""
    dram = ttnn.DRAM_MEMORY_CONFIG
    drafts = ttnn.allocate_tensor_on_device(ttnn.Shape([5 * U, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    me_all = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, 256]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
    return drafts, me_all


def _mstep_cores(mesh, ntiles, max_cores=None):
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    if max_cores:
        allc = allc[:max_cores]
    NT = -(-ntiles // len(allc))
    C = -(-ntiles // NT)
    return allc[:C], NT


def markov_step(i, src, lrm, head_m, embed_m, shard, cols, U, T, drafts, me_all, trid=True, max_cores=None):
    """Markov step i of the drafter as ONE program (DSV41_DRAFT_MCHAIN). src: step 0 the draft input ids (uint32 RM, rows 0..U-1 = the bonus
    tokens), else the all-gathered pair tiles of step i - 1 (fp32 TILE [1,1,U,64 cols]). Selects the step's token (pair_select's rule), looks up
    its markov-embedding row, computes the bias row (matmul with the markov head, the stock accumulation), adds logits rows i U .. i U + U - 1,
    and returns this chip's argpack pair tile [1,1,U,64] (madd_argpack's output). Core 0 also writes the token into ``drafts`` rows (i - 1) U + u
    (i >= 1) and the embedding row into ``me_all`` rows i U + u (step 0 also zeroes rows T .. 31)."""
    mesh = lrm.device()
    V = int(lrm.shape[3])
    R = int(me_all.shape[2])
    assert mchain_ok(lrm, head_m, embed_m, U, R) and T == 5 * U and 0 <= i < 5
    ntiles = V // 32
    KT = 8
    cores, NT = _mstep_cores(mesh, ntiles, max_cores)
    C = len(cores)
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, U, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    mode = 0 if i == 0 else 1
    rx, ry = cores[0]
    red = mesh.worker_core_from_logical_core(ttnn.CoreCoord(rx, ry))
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(cores):
        n0 = c * NT
        nt = min(NT, ntiles - n0)
        rt_r[cx][cy] = [n0, nt, int(c == 0), i * U, (i - 1) * U if i > 0 else 0]
        rt_w[cx][cy] = [n0, nt, c, red.x, red.y]
        rt_c[cx][cy] = [nt]
    IN0, W, LG, MM, SUM, PART, OUT, SCR = 0, 1, 2, 3, 4, 5, 6, 7
    scr = 2 * cols * U * 64 + U * 64 + 2 * U * 512 + 1024
    cbs = [
        _cb(core_set, IN0, KT, 2048, ttnn.bfloat16),
        _cb(core_set, W, NT * KT, 2048, ttnn.bfloat16),
        _cb(core_set, LG, NT, 4096, ttnn.float32),
        _cb(core_set, MM, 2, 4096, ttnn.float32),
        _cb(core_set, SUM, NT, 4096, ttnn.float32),
        _cb(core_set, PART, 1, -(-C * U * 16 // 64) * 64, ttnn.float32),
        _cb(core_set, OUT, 1, 8192, ttnn.float32),
        _cb(core_set, SCR, 1, scr, ttnn.uint32),
    ]
    reader = _kernel(
        f"{KDIR}/mstep_reader.cpp",
        core_set,
        [IN0, LG, SCR, U, int(shard), int(cols), mode, 512, V * 4, T]
        + _acc(src)
        + _acc(embed_m)
        + _acc(lrm)
        + _acc(me_all)
        + _acc(drafts),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        [
            src.buffer_address(),
            embed_m.buffer_address(),
            lrm.buffer_address(),
            me_all.buffer_address(),
            drafts.buffer_address(),
        ],
    )
    writer = _kernel(
        f"{KDIR}/mstep_writer.cpp",
        core_set,
        [W, SUM, PART, OUT, U, C, ntiles, KT, int(trid)] + _acc(head_m) + _acc(out),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        [head_m.buffer_address(), out.buffer_address()],
    )
    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[LG] = modes[MM] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = _kernel(f"{KDIR}/mstep_compute.cpp", core_set, [IN0, W, LG, MM, SUM, KT], rt_c, cc, [])
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0)],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0xD12,
        i,
        U,
        T,
        R,
        V,
        int(shard),
        int(cols),
        C,
        NT,
        int(trid),
        tuple(_acc(src)),
        tuple(_acc(embed_m)),
        tuple(_acc(lrm)),
        tuple(_acc(head_m)),
        tuple(_acc(me_all)),
        tuple(_acc(drafts)),
        tuple(_acc(out)),
    )
    io = [src, lrm, head_m, embed_m, drafts, me_all, out]
    from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

    io, prog = _FZD.host_guest(mesh, io, prog)
    ttnn.generic_op(io, prog)
    return out


def markov_final(pair, embed_m, shard, cols, U, T, drafts):
    """The last draft token of the chain: pair_select's token rule on the gathered pairs of step 4 -> ``drafts`` rows 4 U + u (one core)."""
    mesh = pair.device()
    core_set = _crs([(0, 0)])
    SCR = 7
    scr = 2 * cols * U * 64 + U * 64 + 2 * U * 512 + 1024
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [0, 0, 1, 0, 4 * U]
    reader = _kernel(
        f"{KDIR}/mstep_reader.cpp",
        core_set,
        [0, 2, SCR, U, int(shard), int(cols), 2, 512, 4, T]
        + _acc(pair)
        + _acc(embed_m)
        + _acc(pair)
        + _acc(pair)
        + _acc(drafts),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [
            pair.buffer_address(),
            embed_m.buffer_address(),
            pair.buffer_address(),
            pair.buffer_address(),
            drafts.buffer_address(),
        ],
    )
    prog = ttnn.ProgramDescriptor(kernels=[reader], semaphores=[], cbs=[_cb(core_set, SCR, 1, scr, ttnn.uint32)])
    prog.custom_program_hash = _hash(
        0xD13, U, T, int(shard), int(cols), tuple(_acc(pair)), tuple(_acc(embed_m)), tuple(_acc(drafts))
    )
    ttnn.generic_op([pair, embed_m, drafts], prog)
    return drafts


# ---- exact skinny matmul (DSV41_XMM) -------------------------------------------------------------------------------
# out [1,1,T,N] = x [1,1,T,K] @ w [1,1,K,N] for T <= 32 rows (one tile row), bit-identical to the stock 1D-multicast matmul
# with the given in0_block_w / compute config: every output tile sees the stock block accumulation (xmm_compute.cpp).
# The data movement differs: x is multicast once to every core (resident, KT tiles), w streams per core in chunks with
# D NoC transaction ids in flight, instead of the stock per-block in0 multicast handshake and two-block in1 buffer.
_XMM_FAIL = set()


def _xmm_int(name, default):
    return int(os.environ.get(name, str(default)))


def _xmm_tb(dt):
    return {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.float32: 4096}.get(dt)


def _xmm_plan(mesh, K, N, wdt, fp32, out_dt, nt=None):
    """-> dict of the program geometry, or None when it does not fit."""
    grid = mesh.compute_with_storage_grid_size()
    gx, gy = int(grid.x), int(grid.y)
    KT, NTILES = K // 32, N // 32
    NT = int(nt or _xmm_int("DSV41_XMM_NT", 0) or -(-NTILES // (gx * gy)))
    C = -(-NTILES // NT)
    if C > gx * gy:
        return None
    rows = -(-C // gx)
    TB = _xmm_tb(wdt)
    dst = 4 if fp32 else 8
    SW = max(d for d in range(1, min(NT, dst) + 1) if NT % d == 0)
    return dict(gx=gx, rows=rows, C=C, NT=NT, SW=SW, KT=KT, NTILES=NTILES, TB=TB)


def xmm_spill(tag, x, w, ckc, dtype=ttnn.float32, memory_config=None):
    """Drop-in for a single-tile-row ``ttnn.matmul(x, w, compute_kernel_config=ckc, dtype=dtype[, core_grid=..., memory_config=...])``
    whose config accumulates through the SPILL path (fp32_dest_acc_en, no packer L1 accumulation): each K block's fp32 partial is
    packed to an fp32 buffer and unpacked back into DST (UnpackToDestFp32) before the next block, both exact, so the result is the
    same sequential fp32 sum over the K tiles for ANY in0_block_w (and any core grid that keeps K on one core). xmm then uses the
    largest block width <= 8 that divides K / 32. Returns None (the caller runs the stock op) where that does not hold.
    """
    try:
        fid, fp32, l1acc = ckc.math_fidelity, bool(ckc.fp32_dest_acc_en), bool(ckc.packer_l1_acc)
        if ckc.math_approx_mode or getattr(ckc, "dst_full_sync_en", False) or not fp32 or l1acc:
            return None
    except AttributeError:
        return None
    KT = int(x.shape[-1]) // 32
    bw = max(d for d in range(1, 9) if KT % d == 0)
    return xmm_try(tag, x, w, bw, fid, True, False, dtype, False, memory_config=memory_config)


def xmm_ok(x, w, bw, out_dtype=ttnn.float32, fp32=True):
    try:
        if len(x.shape) != 4 or len(w.shape) != 4 or int(x.shape[0]) * int(x.shape[1]) != 1:
            return False
        if int(w.shape[0]) * int(w.shape[1]) != 1 or int(x.shape[3]) != int(w.shape[2]):
            return False
        if x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT or x.dtype != ttnn.bfloat16:
            return False
        if w.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or out_dtype not in (ttnn.float32, ttnn.bfloat16):
            return False
        if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
        if w.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
        if w.memory_config().buffer_type != ttnn.BufferType.DRAM:
            return False
        T, K, N = int(x.shape[2]), int(x.shape[3]), int(w.shape[3])
        if T > 32 or K % 32 or N % 32 or (K // 32) % bw:
            return False
        if (K // 32) * 2048 > _xmm_int("DSV41_XMM_IN0_KB", 352) * 1024:
            return False
        return _xmm_plan(x.device(), K, N, w.dtype, fp32, out_dtype) is not None
    except Exception:
        return False


def xmm(x, w, bw, fidelity, fp32=True, l1acc=True, out_dtype=ttnn.float32, out_rm=False, memory_config=None, nt=None):
    """x [1,1,T,K] bf16 TILE (T <= 32), w [1,1,K,N] bf16 / bfp8 TILE (DRAM interleaved) -> [1,1,T,N] (``out_dtype`` TILE,
    or fp32 ROW_MAJOR with ``out_rm``): the stock ``ttnn.matmul(x, w, program_config=<1D mcast, in0_block_w=bw>,
    compute_kernel_config=<fidelity, fp32_dest_acc_en=fp32, packer_l1_acc=l1acc>, dtype=out_dtype)`` bit for bit.
    """
    io, prog, out = xmm_desc(x, w, bw, fidelity, fp32, l1acc, out_dtype, out_rm, memory_config, nt)
    ttnn.generic_op(io, prog)
    return out


def xmm_rows(x, w, nt=None):
    """grid rows one xmm program of x @ w occupies"""
    p = _xmm_plan(x.device(), int(x.shape[3]), int(w.shape[3]), w.dtype, True, ttnn.float32, nt)
    return p["rows"]


def xmm_desc(
    x,
    w,
    bw,
    fidelity,
    fp32=True,
    l1acc=True,
    out_dtype=ttnn.float32,
    out_rm=False,
    memory_config=None,
    nt=None,
    row0=0,
    wait=None,
    sig=None,
):
    """xmm as (io tensors, ProgramDescriptor, out) without running it; ``row0``: first grid row of its core rectangle.
    Chains (tt/fzd.py): ``wait`` = (semaphore id, count): the sender cores read x only after that many counts (the semaphore is
    added on this rectangle); ``sig`` = (semaphore id, [(noc x, noc y)]): every active core counts there once its output tiles
    are written and read back."""
    mesh = x.device()
    T, K, N = int(x.shape[2]), int(x.shape[3]), int(w.shape[3])
    p = _xmm_plan(mesh, K, N, w.dtype, fp32, out_dtype, nt)
    KT, NT, SW, TB, C, gx, rows, NTILES = (p[k] for k in ("KT", "NT", "SW", "TB", "C", "gx", "rows", "NTILES"))
    NB = KT // bw
    L1ACC = int(bool(l1acc) and NB > 1)
    part_dt = (ttnn.float32 if fp32 else ttnn.bfloat16) if L1ACC else (ttnn.float32 if fp32 else out_dtype)
    if out_rm:
        assert out_dtype == ttnn.float32
    cdt = out_dtype
    chunk_b = _xmm_int("DSV41_XMM_CHUNK_KB", 16) * 1024
    KC = bw
    for kc in range(bw, KT + 1, bw):
        if KT % kc == 0 and kc * NT * TB <= chunk_b:
            KC = kc
    D = max(1, min(14, _xmm_int("DSV41_XMM_DEPTH", 8), KT // KC))
    RING = D + 2
    S = max(1, min(_xmm_int("DSV41_XMM_SENDERS", 4), C, KT))
    S = -(-KT // -(-KT // S))  # every sender holds at least one page
    cores = [(cx, cy) for cy in range(row0, row0 + rows) for cx in range(gx)]
    NC = len(cores)
    core_set = _crs(cores)
    mem = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if out_rm:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, N]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, mesh, mem)
    else:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, N]), out_dtype, ttnn.TILE_LAYOUT, mesh, mem)
    c0 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, row0))
    c1 = mesh.worker_core_from_logical_core(ttnn.CoreCoord(gx - 1, row0 + rows - 1))
    per = -(-KT // S)
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        n0 = i * NT
        nv = max(0, min(NT, NTILES - n0)) if i < C else 0
        s_on = i < S
        p0 = i * per if s_on else 0
        npg = max(0, min(per, KT - p0)) if s_on else 0
        rt_r[cx][cy] = [n0, nv]
        rt_w[cx][cy] = [i + 1 if s_on else 0, p0, npg, c0.x, c0.y, c1.x, c1.y, n0, nv] + (
            [len(sig[1])] + [v for xy in sig[1] for v in xy] if sig else []
        )
        rt_c[cx][cy] = [nv]
    IN0, IN1, PART, OUT = 0, 1, 2, 3
    ptb = _xmm_tb(part_dt)
    otb = _xmm_tb(cdt)
    cbs = [
        _cb(core_set, IN0, KT, 2048, ttnn.bfloat16),
        _cb(core_set, IN1, RING * KC * NT, TB, w.dtype),
        _cb(core_set, PART, NT, ptb, part_dt),
        _cb(core_set, OUT, NT, otb, cdt),
    ]
    reader = _kernel(
        f"{KDIR}/xmm_reader.cpp",
        core_set,
        [IN1, KT, KC, NT, NTILES, TB, D, RING] + _acc(w),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        [w.buffer_address()],
    )
    defs = []
    if wait:
        defs += [("FZ_WAIT", "1"), ("FZ_WAIT_SEM", str(wait[0])), ("FZ_WAIT_N", str(wait[1]))]
    if sig:
        defs += [("FZ_SIG", "1"), ("FZ_SIG_SEM", str(sig[0]))]
    writer = _kernel(
        f"{KDIR}/xmm_writer.cpp",
        core_set,
        [IN0, OUT, KT, NT, S, NC, otb, int(bool(out_rm)), T, N * 4] + _acc(x) + _acc(out),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        [x.buffer_address(), out.buffer_address()],
        defines=defs,
    )
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=bool(fp32), math_approx_mode=False)
    if fp32 and part_dt == ttnn.float32:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[PART] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
    compute = _kernel(
        f"{KDIR}/xmm_compute.cpp", core_set, [IN0, IN1, PART, OUT, bw, KT, KC, NT, SW, L1ACC], rt_c, cc, []
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute],
        semaphores=[ttnn.SemaphoreDescriptor(id=s, core_ranges=core_set, initial_value=0) for s in range(S)]
        + ([ttnn.SemaphoreDescriptor(id=wait[0], core_ranges=core_set, initial_value=0)] if wait else []),
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0xD14,
        T,
        K,
        N,
        bw,
        str(fidelity),
        int(bool(fp32)),
        L1ACC,
        str(out_dtype),
        int(bool(out_rm)),
        str(w.dtype),
        NT,
        SW,
        KC,
        D,
        S,
        NC,
        tuple(_acc(x)),
        tuple(_acc(w)),
        tuple(_acc(out)),
        *((("row0", row0),) if row0 else ()),
        *((("chain", tuple(wait or ()), (sig[0], len(sig[1])) if sig else ()),) if (wait or sig) else ()),
    )
    return [x, w, out], prog, out


def xmm_layout(x, w, nt=None, row0=0):
    """(active cores C, sender count S, logical cores of the rectangle) of xmm_desc(x, w, .., nt, row0): what a chain needs to
    count and to signal"""
    mesh = x.device()
    K, N = int(x.shape[3]), int(w.shape[3])
    p = _xmm_plan(mesh, K, N, w.dtype, True, ttnn.float32, nt)
    KT, C, gx, rows = p["KT"], p["C"], p["gx"], p["rows"]
    S = max(1, min(_xmm_int("DSV41_XMM_SENDERS", 4), C, KT))
    S = -(-KT // -(-KT // S))
    return C, S, [(cx, cy) for cy in range(row0, row0 + rows) for cx in range(gx)]


def xmm_try(tag, x, w, bw, fidelity, fp32=True, l1acc=True, out_dtype=ttnn.float32, out_rm=False, memory_config=None):
    """xmm() if it applies and has not failed before for ``tag`` (the first call of a site is the eager compile pass: a program that
    cannot be built there, e.g. its circular buffers clash with live L1 tensors, is remembered and the caller falls back), else None.
    """
    if tag in _XMM_FAIL or not xmm_ok(x, w, bw, out_dtype, fp32):
        return None
    try:
        return xmm(x, w, bw, fidelity, fp32, l1acc, out_dtype, out_rm, memory_config=memory_config)
    except Exception as e:  # noqa: BLE001
        _XMM_FAIL.add(tag)
        print(f"DSV41_XMM {tag}: falling back to ttnn.matmul ({type(e).__name__}: {str(e)[:200]})", flush=True)
        return None


def xmm_matmul(tag, x, w, ckc, dtype=ttnn.float32, out_rm=False, program_config=None):
    """Drop-in for ``ttnn.matmul(x, w, compute_kernel_config=ckc, dtype=dtype[, program_config=program_config])`` (out_rm: followed by
    ``to_layout(ROW_MAJOR)``) via xmm_try, or None (the caller runs the stock op). Without a program config the stock op picks the 1D
    in0-multicast config of a narrow single-tile-row matmul, in0_block_w = 2 for an even K tile count, else 1."""
    T, K, N = int(x.shape[-2]), int(x.shape[-1]), int(w.shape[-1])
    if program_config is not None:
        if (
            not isinstance(program_config, ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig)
            or not program_config.mcast_in0
        ):
            return None
        if int(program_config.per_core_M) != 1 or program_config.fused_activation is not None:
            return None
        bw = int(program_config.in0_block_w)
    else:
        if T > 32 or N < 288:  # (narrow: width / height > 8 tiles)
            return None
        bw = 2 if (K // 32) % 2 == 0 else 1
    try:
        fid, fp32, l1acc = ckc.math_fidelity, bool(ckc.fp32_dest_acc_en), bool(ckc.packer_l1_acc)
        if ckc.math_approx_mode or getattr(ckc, "dst_full_sync_en", False):
            return None
    except AttributeError:
        return None
    return xmm_try(tag, x, w, bw, fid, fp32, l1acc, dtype, out_rm)

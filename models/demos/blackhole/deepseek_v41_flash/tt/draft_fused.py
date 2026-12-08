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
    rope_inplace; only where the stock rotation is rope_inplace (DSV41_DRAFT_WM_FUSED_ROPE=1, DSV41_ATTN_FUSED_ROPE on) and T <= 32."""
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
    as with ``attn_fused.rope_concat``; every consumer up to the all-reduce is row-independent and the caller views T rows)."""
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
    T, BS, PW = int(src.shape[1]), int(cache.shape[2]), int(pt.shape[-1])
    assert cache.dtype == ttnn.bfloat16 and cache.layout == ttnn.TILE_LAYOUT and int(cache.shape[1]) == 1
    assert src.dtype == ttnn.bfloat16 and src.layout == ttnn.TILE_LAYOUT and int(src.shape[-1]) == 512
    assert int(cache.shape[-1]) == 512 and BS % 32 == 0 and 1 <= len(idxs) <= 8
    assert sorted(b for g in groups for b in g) == list(range(T))
    mesh = src.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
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
        0xD04, T, NI, PW, BS, tuple(tuple(sorted(g)) for g in groups), tuple(_acc(src)), tuple(_acc(pt)),
        tuple(_acc(idxs[0])), tuple(_acc(cache)),
    )
    ttnn.generic_op([src, pt] + list(idxs) + [cache], prog)
    return cache


def rope_rows(c_tab, s_tab, idxs):
    """c_tab / s_tab: compact bf16 ROW_MAJOR [P,64] cos / sin tables (rope_compact.CompactRope.t), idxs: one or two uint32 ROW_MAJOR [T,1] position
    tensors -> per set (Ch, Sh, nSh), each bf16 TILE [1,T,1,512] DRAM: ``full("C")`` / ``full("S")`` / ``neg(full("S"))`` of the looked-up rows."""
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
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, CB, 1, 8 * 2048 + 320, ttnn.bfloat16)])
    prog.custom_program_hash = _hash(0xD05, tuple(Ts), tuple(_acc(idxs[0])), tuple(_acc(c_tab)), tuple(_acc(outs[0][0])))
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
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, T, 1, 512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(3)
    )
    ov, od = rope_out(Tv), rope_out(Td)
    mask = ttnn.allocate_tensor_on_device(
        ttnn.Shape([Td, 1, nh, L_D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    ring_j = [
        ttnn.allocate_tensor_on_device(ttnn.Shape([Tv]), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        for _ in range(n)
    ]
    cores = allc[: Tv + Td + 1]
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    for i, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [0, i] if i < Tv else ([1, i - Tv] if i < Tv + Td else [2, 0])
    pos_pb, pos_epp = _rm_pages(pos_v)
    f_pb, f_epp = _rm_pages(f_rows)
    common = [pos_v.buffer_address(), f_rows.buffer_address(), c_tab.buffer_address(), s_tab.buffer_address(), mask_tab.buffer_address()]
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
    reference's single reduce_tile chain (a split sum changes the roundings), and sends rs back; every core normalises its own tiles."""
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
        ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=True),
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
    +0.0 for a bf16 denormal too, as the stock tilize does (one-chip test stream4: a denormal and a -0.0 column both come out +0.0)."""
    assert table.dtype == ttnn.bfloat16 and table.layout == ttnn.ROW_MAJOR_LAYOUT and int(table.shape[-1]) == 5120
    assert tok.dtype == ttnn.uint32 and tok.layout == ttnn.ROW_MAJOR_LAYOUT
    T = int(tok.shape[0])
    assert 1 <= T <= 32
    NCT = 160
    mesh = table.device()
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    cpr = min(len(allc) // T, NCT)
    nc = -(-NCT // cpr)
    cpr = -(-NCT // nc)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([T, 1, 4, 5120]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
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
    prog.custom_program_hash = _hash(0xD08, T, tuple(ct))
    ttnn.generic_op([tok, table, out], prog)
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
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, U, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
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
        f"{KDIR}/madd_reader.cpp", core_set, [CA, CBB, V * 4] + _acc(lrm) + _acc(bias), rt_r, ttnn.ReaderConfigDescriptor(), common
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
    prog.custom_program_hash = _hash(0xD09, U, V, C, L, row0, dbg is not None, tuple(_acc(lrm)), tuple(_acc(bias)), tuple(_acc(out)))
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
    logits: fp32 TILE [1,1,T,E] (the gate matmul), zero / bias: fp32 TILE [1,1,1,E] -> (score, rank) fp32 TILE in the logits' memory config."""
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
    cores = [(t % grid.x, t // grid.x) for t in range(Et)]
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
    prog.custom_program_hash = _hash(0xD0A, E, beta, threshold, tuple(_acc(logits)), tuple(_acc(zero)), tuple(_acc(bias)), tuple(_acc(score)))
    ttnn.generic_op([logits, zero, bias, score, rank], prog)
    return score, rank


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
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, R]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    core_set = _crs([(0, 0)])
    CI, CS, CO, CR = 0, 1, 2, 3
    cbs = [
        _cb(core_set, CI, 1, 4096, ttnn.float32),
        _cb(core_set, CS, 1, 4096, ttnn.float32),
        _cb(core_set, CO, 1, 4096, ttnn.uint32),
        _cb(core_set, CR, 1, 128, ttnn.uint32),
    ]
    sbits = struct.unpack("<I", struct.pack("<f", scale))[0]
    reader = _kernel(f"{KDIR}/cq_reader.cpp", core_set, [CI, CS, sbits] + _acc(conf), ttnn.RuntimeArgs(), ttnn.ReaderConfigDescriptor(), [conf.buffer_address()])
    writer = _kernel(f"{KDIR}/cq_writer.cpp", core_set, [CO, CR, R] + _acc(out), ttnn.RuntimeArgs(), ttnn.WriterConfigDescriptor(), [out.buffer_address()])
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64
    modes[CI] = modes[CS] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    DF_FLOAT32, DF_UINT32 = 0, 24  # tt::DataFormat
    compute = _kernel(f"{KDIR}/cq_compute.cpp", core_set, [CI, CS, CO, DF_FLOAT32, DF_UINT32], ttnn.RuntimeArgs(), cc, [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    prog.custom_program_hash = _hash(0xD0B, R, sbits, tuple(_acc(conf)), tuple(_acc(out)))
    ttnn.generic_op([conf, out], prog)
    return out

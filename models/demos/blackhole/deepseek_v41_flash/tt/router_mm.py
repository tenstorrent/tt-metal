# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused JIT router (``ttnn.generic_op``): split-K fp32 gate matmul + sqrt(softplus) + bias + exact top-k, ONE program.

Replaces the 4 ops of ``DSV41Gate._forward_fused`` (``ttnn.matmul`` fp32 HiFi4 on 6 cores 22 us, ``ttnn.add(activations)`` 6 us,
``ttnn.add(bias)`` 2.7 us, ``router_select`` 9.8 us).  Core (n, s) of a 12 x S grid (the 12 cores of a K slice are a 6 x 2 rectangle)
owns column tile n (12 tiles = 384 experts) and K slice s of S:
  * it accumulates its 160/S tiles in fp32 (same LLK matmul / fidelity / fp32 dest as the ttnn op; the bf16 x tile page is read
    half-size, rows 0..15) and the S-1 other slices send their partial tile to core (n, 0),
  * (n, 0) sums the partials (fixed order), applies the same SFPU softplus / sqrt and the bias add as the ttnn chain
    (INP_FLOAT32 polynomials: bit-identical to the ttnn ops), keeping the fp32 ``rank`` / ``score`` tiles in L1,
  * row t is owned by core (t % 12, (t / 12) % S): it pulls the row's 384 ranks / scores from the 12 reducers' L1, selects the
    exact fp32 top-k (lowest index wins ties), and writes w_i = bf16(score_i / (sum score + eps) * scale) and the uint16 ids.
With S == 1 everything is bit-identical to the ttnn chain + router_select; with S > 1 the K summation order differs (fp32 noise),
unless DSV41_ROUTER_CHAIN=1 (call time): then the S cores of a column run their matmuls one after the other, each starting from
the fp32 running sum of the slices before it (K summed in the order of one core: bit-identical, the weight reads stay parallel).
"""

import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash, _kernel
from models.demos.blackhole.deepseek_v41_flash.tt.router_select import _bits

KT = 160  # 5120 / 32
NT = 12  # 384 / 32
GX, GY = (
    12,
    1,
)  # the NT cores of a K slice: logical x 0..GX-1, rows GY*s .. (core n = (n % GX, GY*s + n // GX)); 6 x 2 also works
SEM_PART, SEM_ROW, SEM_FA, SEM_FB = (
    0,
    1,
    2,
    3,
)  # partial arrivals, row arrivals, intra-core scan hand-shake (writer <-> reader RISC)


def relayout_weight(w, S):
    """w [5120, 384] (torch) -> torch [1, 1, KS*NT*S*32, 32]: tile page j*NT*S + n*S + s = w[(s*KS + j)*32 : +32, n*32 : +32]
    (step j of all cores reads consecutive pages = all DRAM banks evenly)."""
    KS = KT // S
    t = w.reshape(S, KS, 32, NT, 32).permute(1, 3, 0, 2, 4)  # [j, n, s, 32, 32]
    return t.reshape(1, 1, KS * NT * S * 32, 32).contiguous()


def router_rbank():
    """DSV41_ROUTER_RBANK=1 (call time; default off): bank-paged router weights (relayout_weight_bank), one B-tile packet per block."""
    return os.environ.get("DSV41_ROUTER_RBANK", "0") == "1"


def router_nocswap():
    """DSV41_ROUTER_NOCSWAP=1 (call time; default off): the router's reader kernel (NCRISC: x and weight reads, owner assist) on NOC 0 and its
    writer (BRISC: partial reduce, gather, top-k) on NOC 1, the reverse of the default. Same reads into the same L1 places, same arithmetic:
    bit-identical; only the routes of the weight responses change (dense2 j1: the weight reads land by the row of the router rectangle).
    """
    return os.environ.get("DSV41_ROUTER_NOCSWAP", "0") == "1"


def router_wbfp8():
    """DSV41_ROUTER_WBFP8=1 (call time; NOT bit-exact, default off): the gate weight as bfp8 tiles (1088 B instead of 2048 B per tile)."""
    return os.environ.get("DSV41_ROUTER_WBFP8", "0") == "1"


def relayout_weight_bank(w, S, nb=8):
    """w [5120, 384] (torch) -> torch [1, 1, slots*KS*nb*32, 32]: core c = n*S + s (column tile n, K slice s) keeps its KS tiles in ONE
    DRAM bank, contiguous: tile j at page nb*((c // nb)*KS + j) + c % nb (interleaved page p sits in bank p % nb at offset (p // nb) * page),
    so a block of B tiles is one B * 2 KB read; pages of the absent cores of the last slot are zero."""
    KS = KT // S
    NC = NT * S
    slots = -(-NC // nb)
    t = w.reshape(S, KS, 32, NT, 32).permute(3, 0, 1, 2, 4).reshape(NC, KS, 32, 32)  # [c = n*S + s, j]
    out = torch.zeros(slots * nb, KS, 32, 32, dtype=w.dtype)
    out[:NC] = t
    out = out.reshape(slots, nb, KS, 32, 32).permute(0, 2, 1, 3, 4)  # [slot, j, bank]
    return out.reshape(1, 1, slots * KS * nb * 32, 32).contiguous()


def bias_tile(bias_torch):
    """[384] fp32 -> torch [1, 1, 32, 384]: the bias in every row (so the kernel adds tile by tile)."""
    return bias_torch.reshape(1, 1, 1, NT * 32).expand(1, 1, 32, NT * 32).contiguous()


def scores_shard_config(T, k):
    """the height-sharded L1 config the MoE dispatch wants for the routing weights (tt_moe_decode_config)"""
    ny = min(8, T)
    nx = (T + ny - 1) // ny
    spec = ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))]),
        [1, k],
        ttnn.ShardOrientation.ROW_MAJOR,
    )
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def router_outputs(mesh, T, k):
    """(weights, ids): the router's outputs in the layouts the MoE dispatch wants (``out_l1``), allocated ahead of the program"""
    mk = lambda dt, mc: ttnn.allocate_tensor_on_device(ttnn.Shape([T, 1, 1, k]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    return mk(ttnn.bfloat16, scores_shard_config(T, k)), mk(ttnn.uint16, ttnn.L1_MEMORY_CONFIG)


def router_fused(
    x,
    wk,
    bias,
    S,
    k,
    eps,
    scale,
    block=None,
    dump=False,
    out_l1=False,
    half=True,
    opage=None,
    gx=None,
    base=(0, 0),
    chain=None,
    rbank=False,
    idle=None,
):
    """x bf16 TILE [1,1,T,5120] (T <= 32), wk = relayout_weight(w, S) (relayout_weight_bank when ``rbank``; bf16, or bfp8 for
    DSV41_ROUTER_WBFP8), bias = bias_tile(b) -> (weights bf16 RM [T,1,1,k],
    indices uint16 RM [T,1,1,k]) [, rank, score fp32 tiles when ``dump``].  ``out_l1``: outputs in the layouts the MoE dispatch
    wants (ids L1 interleaved, weights height-sharded L1).  ``half``: SFPU over rows 0..15 only (T <= 16)."""
    prog, io, outs = router_program(
        x, wk, bias, S, k, eps, scale, block, dump, out_l1, half, opage, gx, base, chain=chain, rbank=rbank, idle=idle
    )
    ttnn.generic_op(
        *CD.host_prog(x.device(), io, prog)
    )  # + a deferred comb Sinkhorn of the mHC front (tt/comb_defer.py)
    return outs


def router_program(
    x,
    wk,
    bias,
    S,
    k,
    eps,
    scale,
    block=None,
    dump=False,
    out_l1=False,
    half=True,
    opage=None,
    gx=None,
    base=(0, 0),
    cores=None,
    signal=None,
    outs=None,
    chain=None,
    rbank=False,
    rpf=None,
    done=None,
    idle=None,
):
    """router_fused's program without running it -> (ProgramDescriptor, io tensors, outputs).  ``cores``: 12 * S logical cores, core
    (n, s) = cores[n * S + s], instead of the gx-wide rectangle at ``base`` (to share a program with kernels on other cores).
    ``signal`` = (NOC coords of cores, semaphore id): every reader increments that semaphore on each of those cores once its weight
    reads have landed.  ``outs`` = (weights, ids) of an earlier build of the same call (no new outputs).  ``chain``: chained split-K
    (None: DSV41_ROUTER_CHAIN).  ``rbank``: ``wk`` is relayout_weight_bank(w, S) (bank-local B-tile packets, every block in flight).
    ``done`` = (NOC coords of cores, semaphore id): every row owner increments that semaphore on each of those cores once its row of
    the outputs is written (DSV41_FZTAIL_DSPO: the MoE dispatch merged into the same program waits for the T increments).
    ``idle`` = (pos tensor [T] int32, rows per user n): DSV41_RFL_IDLEMASK, the row owner of a row whose user is idle (pos of the user's
    first row <= 0) writes the picks (weights and ids) of the first live row instead of its own (router_fused_writer IDLE_REMAP).
    """
    _, _, T, K = (int(v) for v in x.shape)
    gx = gx or GX
    gy = NT // gx
    assert T <= 32 and K == KT * 32 and KT % S == 0 and gy * S <= 10
    KS = KT // S
    B = block or next(b for b in (10, 8, 5, 4, 2, 1) if KS % b == 0)
    wb8 = wk.dtype == ttnn.bfloat8_b  # DSV41_ROUTER_WBFP8: the caller passes the bfp8 copy of the gate weight
    assert wb8 or wk.dtype == ttnn.bfloat16
    mesh = x.device()
    bx, by = base
    px = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(bx + c, 0)).x for c in range(gx)]
    py = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, by + r)).y for r in range(gy * S)]
    mk = lambda dt, mc: ttnn.allocate_tensor_on_device(ttnn.Shape([T, 1, 1, k]), dt, ttnn.ROW_MAJOR_LAYOUT, mesh, mc)
    if outs is not None:
        w_out, i_out = outs
    elif out_l1:
        w_out, i_out = mk(ttnn.bfloat16, scores_shard_config(T, k)), mk(ttnn.uint16, ttnn.L1_MEMORY_CONFIG)
    else:
        w_out, i_out = mk(ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG), mk(ttnn.uint16, ttnn.DRAM_MEMORY_CONFIG)
    opage = opage or k * 2
    if dump:
        mkt = lambda: ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, T, NT * 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
        rank, score = mkt(), mkt()
    else:
        rank, score = bias, bias  # accessor placeholders (never written)
    if cores is None:
        cores = [ttnn.CoreCoord(bx + n % gx, by + gy * s + n // gx) for n in range(NT) for s in range(S)]
        core_set = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(bx, by), ttnn.CoreCoord(bx + gx - 1, by + gy * S - 1))]
        )
        table = None
    else:
        assert len(cores) == NT * S
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        phys = [mesh.worker_core_from_logical_core(c) for c in cores]
        table = [v for p in phys for v in (p.x, p.y)]
    chain = S > 1 and (chain if chain is not None else os.environ.get("DSV41_ROUTER_CHAIN", "0") == "1")
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for s in range(S):
        for n in range(NT):
            cx, cy = cores[n * S + s].x, cores[n * S + s].y
            rt_r[cx][cy] = [n, s]
            rt_w[cx][cy] = [n, s]
            rt_c[cx][cy] = [1 if s == 0 else 0, s]
    f32, bf = ttnn.float32, ttnn.bfloat16
    CX, CW, CP, CR, CB, CK, CS, CG, CO = range(9)
    cbs = [
        _cb(core_set, CX, KS, 2048, bf),
        _cb(core_set, CW, KS, 1088 if wb8 else 2048, ttnn.bfloat8_b if wb8 else bf),
        _cb(core_set, CP, 1, 4096, f32),
        _cb(core_set, CR, max(1, S - 1), 4096, f32),
        _cb(core_set, CB, 1, 4096, f32),
        _cb(core_set, CK, 1, 4096, f32),
        _cb(core_set, CS, 1, 4096, f32),
        _cb(core_set, CG, 1, 4096, f32),
        _cb(core_set, CO, 1, 128, f32),
    ] + ([_cb(core_set, 9, 1, 128, ttnn.int32)] if idle is not None else [])
    XB = 1024 if T <= 16 else 2048
    swap = router_nocswap()
    rcfg = (
        ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
        if swap
        else ttnn.ReaderConfigDescriptor()
    )
    wcfg = (
        ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1)
        if swap
        else ttnn.WriterConfigDescriptor()
    )
    reader = _kernel(
        "router_mm_reader.cpp",
        core_set,
        [CX, CW, KS, B, XB, NT * S, T, CG, SEM_FA, SEM_FB, k] + _acc(x) + _acc(wk),
        rt_r,
        None,
        rcfg,
        common=[x.buffer_address(), wk.buffer_address()]
        + [v for p in (signal[0] if signal else []) for v in (p.x, p.y)]
        + ([rpf.buffer_address()] if rpf is not None else []),
    )
    stream = os.environ.get("DSV41_ROUTER_STREAM", "0") == "1"  # call time: every weight read of the slice in flight
    reader.defines = (
        [(f"SKIP{c.upper()}", "1") for c in os.environ.get("RMM_SKIP", "")]
        + ([("STREAM", "1")] if stream else [])
        + ([("SIGNAL_N", str(len(signal[0]))), ("SIGNAL_SEM", str(signal[1]))] if signal else [])
        + ([("CHAIN", "1")] if chain else [])
        + ([("RBANK", "1")] if rbank else [])
        + ([("RWBFP8", "1")] if wb8 else [])
        # DSV41_KF_TAIL_RPF: this core's KS weight tiles are already in the L1 buffer rpf (tt/kft_fpf.py), read locally
        + ([("KFT_RPF", "1")] if rpf is not None else [])
    )
    assert rpf is None or not (stream or rbank or wb8), "DSV41_KF_TAIL_RPF: the stock reader path only"
    writer = _kernel(
        "router_fused_writer.cpp",
        core_set,
        [
            CP,
            CR,
            CB,
            CK,
            CS,
            CG,
            CO,
            S,
            SEM_PART,
            SEM_ROW,
            T,
            k,
            _bits(eps),
            _bits(scale),
            int(dump),
            opage,
            gx,
            SEM_FA,
            SEM_FB,
        ]
        + _acc(bias)
        + _acc(w_out)
        + _acc(i_out)
        + _acc(rank)
        + _acc(score)
        + (_acc(idle[0]) if idle is not None else []),
        rt_w,
        None,
        wcfg,
        common=[
            bias.buffer_address(),
            w_out.buffer_address(),
            i_out.buffer_address(),
            rank.buffer_address(),
            score.buffer_address(),
        ]
        + (table if table is not None else px + py)
        + ([v for p in done[0] for v in (p.x, p.y)] if done else [])
        + ([idle[0].buffer_address()] if idle is not None else []),
    )
    n_common_w = 5 + len(table if table is not None else px + py) + (2 * len(done[0]) if done else 0)
    writer.defines = (
        ([("CORE_TABLE", "1")] if table is not None else [])
        + ([("CHAIN", "1")] if chain else [])
        + (
            [
                ("DSPO_SIG_N", str(len(done[0]))),
                ("DSPO_SEM", str(done[1])),
                ("DSPO_BASE", str(5 + len(table if table is not None else px + py))),
            ]
            if done
            else []
        )
        + (
            [
                ("IDLE_REMAP", "1"),
                ("IR_N", str(int(idle[1]))),
                ("IR_POS_ADDR", str(n_common_w)),
                ("IR_CB", "9"),
                ("IR_SEM", "4"),
            ]
            if idle is not None
            else []
        )
    )
    cc = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for c in (CP, CR, CB):
        modes[c] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    compute = _kernel(
        "router_mm_compute.cpp",
        core_set,
        [CX, CW, CP, CR, CB, CK, CS, KS, B, S, _bits(1.0), _bits(1.0), _bits(20.0), int(T <= 16 and half)],
        rt_c,
        None,
        cc,
    )
    compute.defines = (
        [("INP_FLOAT32", "1")]  # fp32 softplus polynomial (as ttnn defines it for fp32 inputs)
        + ([("CHAIN", "1")] if chain else [])
        + ([("RWBFP8", "1")] if wb8 else [])
    )
    sems = [
        ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0)
        for i in range(5 if idle is not None else 4)
    ]
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    prog.custom_program_hash = _hash(
        0x5B4,
        gx,
        base,
        int(half),
        T,
        S,
        B,
        XB,
        k,
        _bits(eps),
        _bits(scale),
        int(dump),
        out_l1,
        opage,
        os.environ.get("RMM_SKIP", ""),
        stream,
        chain,
        bool(rbank),
        bool(wb8),
        rpf.buffer_address() if rpf is not None else -1,
        swap,
        tuple((p.x, p.y) for p in signal[0]) if signal else (),
        signal[1] if signal else -1,
        tuple((p.x, p.y) for p in done[0]) if done else (),
        done[1] if done else -1,
        tuple(px),
        tuple(py),
        tuple(table or ()),
        tuple(_acc(x)),
        tuple(_acc(wk)),
        tuple(_acc(bias)),
        tuple(_acc(w_out)),
        tuple(_acc(i_out)),
        tuple(_acc(rank)),
        tuple(_acc(score)),
        (int(idle[1]),) + tuple(_acc(idle[0])) if idle is not None else (),
    )
    io = [x, wk, bias, rank, score, w_out, i_out] if dump else [x, wk, bias, w_out, i_out]
    if idle is not None:
        io.append(idle[0])
    if rpf is not None:
        io.append(rpf)
    return prog, io, ((w_out, i_out, rank, score) if dump else (w_out, i_out))

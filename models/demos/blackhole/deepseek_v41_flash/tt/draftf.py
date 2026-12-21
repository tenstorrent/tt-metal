# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused draft step (DSV41_DRAFTF_*, default off): spec2 Stage B's sampled drafting tail as ONE markov chain.

With DSV41_SPEC2_SAMPLED the drafter ran the stock markov tail (greedy users' drafts) and then the sampled tail (per step: bias matmul,
slice, add, to_layout, typecast, ttnn.topk, two all-gathers, s2_draw). DSV41_DRAFTF_CHAIN=1 runs one chain of ``fstep`` programs, each the
stock ``markov_step`` (draft_fused.py) whose writer also keeps the top-32 of the bf16-rounded biased logits and whose reader draws the token
of sampled-draft users from the drafter law (s2_draw.cpp's arithmetic), so one program and one all-gather per step serve both kinds of user:
  - greedy users (parameter word P_DRAFT == 0): the stock chain bit for bit (same bias matmul / add programs, same argmax rule), so their
    drafts and confidences equal the flag-off round's;
  - sampled users: the law of the 8 columns' top-32 candidates, the draw, the store row 5 u + step for the next round's verify, exactly as
    s2_draw.cpp; the candidates equal the stock tail's except where bf16 values tie at the 32nd place (any candidate set gives an exact law,
    because the verify reads the law the draw used from the store).
Kernels: draft_kernels/fstep_reader.cpp, fstep_writer.cpp, mstep_compute.cpp (unchanged)."""

import math
import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import KDIR, _crs, _kernel, _mstep_cores, mchain_ok
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash


def flag(name, default="0"):
    return os.environ.get(name, default) == "1"


def chain_on():
    return flag("DSV41_DRAFTF_CHAIN")


def l1_note(md, tag):
    """DSV41_DRAFTF_L1=1: the L1 allocator's reading (host-side state, no device sync: safe inside a trace capture) for the budget table."""
    if flag("DSV41_DRAFTF_L1"):
        mv = ttnn.get_memory_view(md, ttnn.BufferType.L1)
        print(
            f"DRAFTF_L1 {tag:28s} allocated/bank {mv.total_bytes_allocated_per_bank:8d} largest_free {mv.largest_contiguous_bytes_free_per_bank:8d}",
            flush=True,
        )


def _up64(b):
    return -(-int(b) // 64) * 64


def fchain_ok(lrm, head_m, embed_m, U, R, bufs):
    return bufs is not None and mchain_ok(lrm, head_m, embed_m, U, R) and int(lrm.shape[3]) // 32 <= 0xFFFF // 32


def _groups(C):
    G = max(1, math.ceil(math.sqrt(C)))
    NG = -(-C // G)
    assert G <= 32 and NG <= 32
    return G, NG


def dbg_bits():
    """DSV41_DRAFTF_DBG (timing breakdown in the one-chip test only; changes the results): 1 no law, 2 no candidates, 4 argmax-only merges."""
    return int(os.environ.get("DSV41_DRAFTF_DBG", "0"))


def _blk(U):
    return _up64(4 * U * 34)


def _reader_ct(
    IN0,
    LG,
    SCR,
    U,
    shard,
    cols,
    mode,
    V,
    T,
    step,
    pslot,
    sslot,
    src,
    embed_m,
    lrm,
    me_all,
    drafts,
    bufs,
    SUM=4,
    PART=5,
    s_rd=0,
):
    return (
        [IN0, LG, SCR, U, int(shard), int(cols), mode, 512, V * 4, T, int(step), pslot, sslot]
        + [SUM, PART, s_rd, _blk(U), dbg_bits()]
        + _acc(src)
        + _acc(embed_m)
        + _acc(lrm)
        + _acc(me_all)
        + _acc(drafts)
        + _acc(bufs.par)
        + _acc(bufs.store)
    )


def _scr_bytes(U, cols, pslot, sslot):
    return 2 * cols * 2 * U * 64 + U * 64 + 2 * U * 512 + 1024 + U * pslot + sslot + 320 + 64 + 64


def fstep(i, src, lrm, head_m, embed_m, shard, cols, U, T, drafts, me_all, bufs, trid=True, max_cores=None):
    """Draft step i as ONE program. src: step 0 the draft input ids (uint32 RM, rows 0..U-1 = the bonus tokens), else the all-gathered step
    tiles of step i - 1 (fp32 TILE [1,1,U,64 cols]). Returns this chip's step tile pair [1,1,U,64] fp32 (fstep_writer.cpp layout). Core 0
    writes draft i - 1 into ``drafts`` rows (i - 1) U + u, the embedding row into ``me_all`` rows i U + u, and sampled users' laws into the
    store rows 5 u + i - 1."""
    mesh = lrm.device()
    V = int(lrm.shape[3])
    R = int(me_all.shape[2])
    assert fchain_ok(lrm, head_m, embed_m, U, R, bufs) and T == 5 * U and 0 <= i < 5
    ntiles = V // 32
    KT = 8
    cores, NT = _mstep_cores(mesh, ntiles, max_cores)
    C = len(cores)
    G, NG = _groups(C)
    core_set = _crs(cores)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, U, 64]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    mode = 0 if i == 0 else 1
    pslot = _up64(bufs.par.buffer_aligned_page_size())
    sslot = _up64(bufs.store.buffer_aligned_page_size())
    noc = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy)) for cx, cy in cores]
    rt_r, rt_w, rt_c = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    assert C >= U
    # DSV41_RFL_FSTEP_ROOTS=1 (call time, default off): one merge level per user (root core u = core u), fstep_writer.cpp FS_ROOTS
    roots = flag("DSV41_RFL_FSTEP_ROOTS") and C <= 128 and U <= 4
    # DSV41_RFL_FSTEP_SORTASC=1 (call time, default off): the scans' heap sorted ascending, copied out reversed (fstep_common.hpp FS_SORTASC)
    sasc = [("FS_SORTASC", "1")] if flag("DSV41_RFL_FSTEP_SORTASC") else []
    lead_xy = [v for u in range(U) for v in (noc[u].x, noc[u].y)]
    for c, (cx, cy) in enumerate(cores):
        n0 = c * NT
        nt = min(NT, ntiles - n0)
        lead = (c // G) * G
        gsize = min(G, C - lead) if c == lead else 0
        rt_r[cx][cy] = [n0, nt, int(c == 0), i * U, (i - 1) * U if i > 0 else 0, c] + lead_xy
        rt_w[cx][cy] = [n0, nt, c, noc[lead].x, noc[lead].y, noc[0].x, noc[0].y, gsize] + (lead_xy if roots else [])
        rt_c[cx][cy] = [nt]
    IN0, W, LG, MM, SUM, PART, OUT, SCR = 0, 1, 2, 3, 4, 5, 6, 7
    blk = _blk(U)
    cbs = [
        _cb(core_set, IN0, KT, 2048, ttnn.bfloat16),
        _cb(core_set, W, NT * KT, 2048, ttnn.bfloat16),
        _cb(core_set, LG, NT, 4096, ttnn.float32),
        _cb(core_set, MM, 2, 4096, ttnn.float32),
        _cb(core_set, SUM, NT, 4096, ttnn.float32),
        _cb(core_set, PART, 1, (G + NG + 4) * blk + (C * 144 if roots else 0), ttnn.uint32),
        _cb(core_set, OUT, 1, 8192, ttnn.float32),
        _cb(core_set, SCR, 1, _up64(_scr_bytes(U, cols, pslot, sslot)), ttnn.uint32),
    ]
    reader = _kernel(
        f"{KDIR}/fstep_reader.cpp",
        core_set,
        _reader_ct(
            IN0,
            LG,
            SCR,
            U,
            shard,
            cols,
            mode,
            V,
            T,
            max(i - 1, 0),
            pslot,
            sslot,
            src,
            embed_m,
            lrm,
            me_all,
            drafts,
            bufs,
            SUM=SUM,
            PART=PART,
            s_rd=G + NG + 3,
        ),
        rt_r,
        ttnn.ReaderConfigDescriptor(),
        [
            src.buffer_address(),
            embed_m.buffer_address(),
            lrm.buffer_address(),
            me_all.buffer_address(),
            drafts.buffer_address(),
            bufs.par.buffer_address(),
            bufs.store.buffer_address(),
        ],
        sasc,
    )
    writer = _kernel(
        f"{KDIR}/fstep_writer.cpp",
        core_set,
        [W, SUM, PART, OUT, U, C, ntiles, KT, int(trid), G, NG, dbg_bits()] + _acc(head_m) + _acc(out),
        rt_w,
        ttnn.WriterConfigDescriptor(),
        [head_m.buffer_address(), out.buffer_address()],
        ([("FS_ROOTS", "1")] if roots else []) + sasc,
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
        semaphores=[
            ttnn.SemaphoreDescriptor(id=0, core_ranges=core_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=core_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=core_set, initial_value=0),
            ttnn.SemaphoreDescriptor(id=3, core_ranges=core_set, initial_value=0),
        ],
        cbs=cbs,
    )
    prog.custom_program_hash = _hash(
        0xDF1,
        int(roots),
        len(sasc),
        dbg_bits(),
        i,
        U,
        T,
        R,
        V,
        int(shard),
        int(cols),
        C,
        NT,
        G,
        int(trid),
        pslot,
        sslot,
        tuple(_acc(src)),
        tuple(_acc(embed_m)),
        tuple(_acc(lrm)),
        tuple(_acc(head_m)),
        tuple(_acc(me_all)),
        tuple(_acc(drafts)),
        tuple(_acc(out)),
        tuple(_acc(bufs.par)),
        tuple(_acc(bufs.store)),
    )
    io = [src, lrm, head_m, embed_m, drafts, me_all, bufs.par, bufs.store, out]
    from models.demos.blackhole.deepseek_v41_flash.tt import fzd as _FZD

    io, prog = _FZD.host_guest(mesh, io, prog)
    ttnn.generic_op(io, prog)
    return out


def ffinal(src, embed_m, shard, cols, U, T, drafts, bufs):
    """The last draft token (draft 4) from the gathered step tiles of step 4: argmax for greedy users, a draw for sampled users (store row
    5 u + 4) -> ``drafts`` rows 4 U + u (core u: user u)."""
    mesh = src.device()
    from models.demos.blackhole.deepseek_v41_flash.tt.spec2_dev import _cores

    cores = _cores(mesh, U)
    core_set = _crs(cores)
    SCR = 7
    pslot = _up64(bufs.par.buffer_aligned_page_size())
    sslot = _up64(bufs.store.buffer_aligned_page_size())
    rt = ttnn.RuntimeArgs()
    for u, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [0, 0, int(u == 0), 0, 4 * U, u]
    reader = _kernel(
        f"{KDIR}/fstep_reader.cpp",
        core_set,
        _reader_ct(0, 2, SCR, U, shard, cols, 2, 1, T, 4, pslot, sslot, src, embed_m, src, src, drafts, bufs),
        rt,
        ttnn.ReaderConfigDescriptor(),
        [
            src.buffer_address(),
            embed_m.buffer_address(),
            src.buffer_address(),
            src.buffer_address(),
            drafts.buffer_address(),
            bufs.par.buffer_address(),
            bufs.store.buffer_address(),
        ],
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[reader],
        semaphores=[],
        cbs=[_cb(core_set, SCR, 1, _up64(_scr_bytes(U, cols, pslot, sslot)), ttnn.uint32)],
    )
    prog.custom_program_hash = _hash(
        0xDF2,
        dbg_bits(),
        U,
        T,
        int(shard),
        int(cols),
        pslot,
        sslot,
        tuple(_acc(src)),
        tuple(_acc(embed_m)),
        tuple(_acc(drafts)),
        tuple(_acc(bufs.par)),
        tuple(_acc(bufs.store)),
    )
    ttnn.generic_op([src, embed_m, bufs.par, bufs.store, drafts], prog)
    return drafts


def l1_bytes(U, cols, V, pslot=256, sslot=320, max_cores=None, grid=(13, 10)):
    """Per-core circular-buffer bytes of fstep and of the stock markov_step (the L1 budget table of DESIGN.md)."""
    ntiles = V // 32
    n = grid[0] * grid[1] if not max_cores else max_cores
    NT = -(-ntiles // n)
    C = -(-ntiles // NT)
    G, NG = _groups(C)
    KT = 8
    common = KT * 2048 + NT * KT * 2048 + NT * 4096 + 2 * 4096 + NT * 4096 + 8192
    stock = common + _up64(-(-C * U * 16 // 64) * 64) + (2 * cols * U * 64 + U * 64 + 2 * U * 512 + 1024)
    fused = common + (G + NG + 4) * _blk(U) + _up64(_scr_bytes(U, cols, pslot, sslot))
    return dict(C=C, NT=NT, G=G, NG=NG, stock=stock, fused=fused)

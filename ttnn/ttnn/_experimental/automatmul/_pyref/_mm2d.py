# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""2D multicast matmul path (prefill): tt-metal's MatmulMultiCoreReuseMultiCastProgramConfig program
(matmul_multicore_reuse_mcast_2d_program_factory.cpp, create_program_mcast_in0_in1) rebuilt as a generic_op program
that reads the weight from the automatmul strip layout. Restricted to: in0 bf16 DRAM/L1 interleaved, out bf16
interleaved, B = 1, no bias, transpose_mcast False, out_block = per-core block, fp32 dest accumulation,
packer L1 accumulation optional, optional fused activation (kernels/mm2d_compute.cpp; tt-metal's SFPU_ACTIVATION /
PACK_RELU forms through amm_act.h). tt-metal's own kernels are used unchanged except the in1 sender
(kernels/mm2d_in1_sender_writer.cpp, IN1_STRIPS read path) and, for an in-place DRAM-interleaved weight (out_perm), the
in1 receiver-writer (kernels/mm2d_in1_receiver_writer.cpp: permuted output columns)."""
import math, os
import ttnn
from . import _debug
from ._hw import KDIR, FID, act_defines, dt_tile_bytes, is_pair, odt_ttnn, out_tile_bytes, probe_coords

# tt-metal's matmul kernels that automatmul builds are its own copies: kernels/tt_mm2d_*.cpp (DESIGN.md, "Kernels:
# automatmul carries its own copies")
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}
NUM_CBS = 64
cdiv = lambda a, b: -(-a // b)


# ----------------------------------------------------------------------------- config choice (no tuning at run time)
# Every candidate config is priced by the first-principles model in _cost2d.py (block-by-block simulation of the
# senders, compute and writer with measured hardware constants; AICLK from the die's TDP contour); the cheapest wins.
# Both in0 senders (tt-metal's, automatmul's read-ahead mm2d_in0_sender.cpp) and both in1 senders (stock, read-ahead)
# are candidates wherever program_2d can build them; the model prices each.
L1_CB_BUDGET = 1400 * 1024
_TB_NAME = {2048: "bf16", 1088: "bf8", 576: "bf4"}


def in0_sender_kind(pcm=None, fidelity=None):
    """The in0 sender when a config does not name one: the debug hook IN0_SENDER, else tt-metal's (the planner always
    names it)."""
    return _debug.get("IN0_SENDER", "tt")


def in0_amm_defines():
    """Switches of mm2d_in0_sender.cpp (W5).
    AMM_IN0_PFCAP=n (default 32; 0 = the release's behaviour): of a prefetched DRAM block of more than AMM_IN0_PFMIN
    (default 48) pages, issue only n pages before the ready block's multicast and the rest after its flag (p02t05,
    2026-11-18: router M=2048 ibw 16 90.6 -> 88.0 us, mtp_fc M=4096 ibw 8 125.0 -> 121.5, k16k M=1024 191.7 -> 189.1,
    router ibw 8 -0.6 %; smaller blocks and L1 input unchanged by construction). (Stateful page reads grouped by bank:
    +7..+10 %, removed: DESIGN.md 3.)"""
    d = []
    if int(os.environ.get("AMM_IN0_PFCAP", "32")) > 0:
        d.append(("IN0_PFCAP", str(int(os.environ.get("AMM_IN0_PFCAP", "32")))))
        d.append(("IN0_PFMIN", str(int(os.environ.get("AMM_IN0_PFMIN", "48")))))
    return d


def in1_slots(num_blocks):
    """in1 CB depth in K-blocks: 3 lets the strips sender read block k + 1 while it multicasts block k without
    waiting for its own compute to free block k - 1's slot (with 2 slots that wait serializes compute and the
    multicast)."""
    return 3 if num_blocks >= 3 else min(num_blocks, 2)


NOB_MAX = 1  # output blocks per core the 2D planner offers (PF; _cost2d.candidates nob). 1 (off) until the
# exabox 237696 hang (ff1_8b M=4096, a nob 2 plan after a nob / nobw plan in one process) is explained: 2D_NOB=2 forces
NOBW_MAX = 1  # ... along N (PF; _cost2d.candidates nobw: one program instead of N chunks); 1 (off) as NOB_MAX
# (2D_NOBW=3 forces)


def _cand_kw():
    """Debug hooks (_debug): force the in0 sender ("tt" | "amm"), the K block, the output subblock ("HxW") or the
    orientation (2D_TR) of every 2D chunk. The automatmul 2D path always offers the transposed orientation (tr)."""
    kw, dbg = {}, _debug.get
    if dbg("IN0_SENDER"):
        kw["in0s"] = (dbg("IN0_SENDER"),)
    if dbg("2D_IBW"):
        kw["ibw_only"] = int(dbg("2D_IBW"))
    if dbg("2D_SUB"):
        kw["sub_only"] = tuple(int(v) for v in dbg("2D_SUB").split("x"))
    # both orientations are priced (PF, TT1-5); 2D_TR=0 / 1 keeps only the untransposed / transposed one
    kw["tr"] = dbg("2D_TR") != "0"
    # PF: up to NOB_MAX output blocks per core along M (AMM_NOB); 2D_NOB=n forces at most n (1: off)
    kw["nob"] = int(dbg("2D_NOB", NOB_MAX))
    kw["nobw"] = int(dbg("2D_NOBW", NOBW_MAX))  # ... and along N (2D_NOBW=1: off)
    if dbg("2D_TR") == "1":
        kw["tr_only"] = True
    return kw


def _cfg_out(t, cfg, terms):
    c = {k: v for k, v in cfg.items() if k not in ("pad", "Nt_full")}
    c["terms"] = dict(t_us=round(t, 2), clk=round(terms["f"], 3), fill=round(terms["fill"], 2),
                      compute=round(terms["compute"], 2), exp_in0=round(terms["exp_in0"], 2),
                      exp_in1=round(terms["exp_in1"], 2), out_tail=round(terms["out_tail"], 2))
    c["t_cal"] = t
    return c


def choose_2d(Mt, Kt, Nt, fidelity, w_tb, grid=(11, 10), budget=L1_CB_BUDGET, io="dram", Nt_full=None, nt0=0, act_cyc=0.0,
              **epi_kw):
    """The cheapest program_2d config for one [Mt, Kt] x [Kt, Nt] program by the model: (t_us, cfg) or None.
    io: "dram" | "l1" | (input in L1, output in L1). budget: L1 bytes per core for the CBs. act_cyc: SFPU cycles per
    output tile of a fused activation."""
    from . import _cost2d

    r = _cost2d.choose(Mt, Kt, Nt, _TB_NAME[w_tb], fidelity, io, grid, budget, w_tb, Nt_full or Nt, nt0,
                       act_cyc=act_cyc, **_cand_kw(), **epi_kw)
    if r is None:
        return None
    t, cfg, terms = r
    return t, _cfg_out(t, cfg, terms)


def plan_2d(Mt, Kt, Nt, fidelity, w_tb, grid=(11, 10), budget=L1_CB_BUDGET, io="dram", bound=None, act_cyc=0.0,
            in0s=None, **epi_kw):
    """plan2d's M / N chunking priced by the model: the fewest M chunks that fit L1, times 1-4 N chunks (each re-reads
    the activation; the model prices that as a program of its own); the cheapest total. -> (t_us, [cfg]) or None.
    epi_kw: the epilogue's candidate filter and output pricing (AutoMatmulWeight.epi_kw: pair, oscale, ocb)."""
    from . import _cost2d

    ckw = _cand_kw()
    if in0s is not None:  # NAT: an L1-sharded input is read through the tt sender's TensorAccessor only
        ckw["in0s"] = in0s
    r = _cost2d.plan(Kt * 32, Nt * 32, Mt * 32, _TB_NAME[w_tb], fidelity, io, grid, budget, w_tb, bound=bound,
                     act_cyc=act_cyc, **ckw, **epi_kw)
    if r is None:
        return None
    t, cfgs = r
    return t, [dict(_cfg_out(c["t_us"], c, c["terms"]), mt0=c["mt0"], nt0=c["nt0"], Mt=c["Mt"], Nt=c["Nt"]) for c in cfgs]


def _crs(*rects):
    rs = [
        ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))
        for (x0, y0, x1, y1) in rects
        if x1 >= x0 and y1 >= y0
    ]
    return ttnn.CoreRangeSet(rs)


def _ta(t):
    return ttnn.TensorAccessorArgs(t).get_compile_time_args()


def program_2d(
    device,
    a,
    w,
    out,
    *,
    Mt,
    Kt,
    Nt,
    grid,
    ibw,
    sub,
    pcm,
    pcn,
    l1acc,
    fidelity,
    in1="interleaved",
    strips=None,
    w_tb=None,
    w_dtype=ttnn.bfloat8_b,
    mt0=0,
    kt8=0,
    kr=0,
    nt0=0,
    Nt_full=None,
    read_ahead=False,
    cb_budget=L1_CB_BUDGET,
    in0_kind=None,
    act=None,
    out_perm=0,
    odt="bf16",
    idt="bf16",
    out_nt0=None,
    out_Nt_full=None,
    w_runs=None,
    rem=0,
    tr=False,
    nob=1,
    nobw=1,
    dst_fp32=True,
):
    """a: [M, K] bf16 tiles; w: weight tensor (interleaved [K, N], or the strip-layout weight for in1='strips');
    out: [M, N] bf16. strips: list of Strip(bank, j, w, c0, off_tiles) when in1='strips'.
    mt0: first row tile of this program's M-chunk (a and out are the full tensors; chunks run as separate programs).
    nt0, Nt: first column tile and width of this program's N-chunk; Nt_full: the full N in tiles (tensor row stride).
    act: fused activation key (_hw.act_key) applied to the output before the final pack. out_perm: Wb of an in-place
    DRAM-interleaved weight (computed column b * Wb + j is output column b + 8 j), 0 otherwise.
    SwiGLU (act "SWIGLU", a paired weight): the columns are gate / up tile pairs; pcn, the subblock width, nt0 and Nt
    are even, the compute packs one tile per pair (sh x sw / 2 per subblock) and the writers get the output geometry
    halved along N (they are tt-metal's, driven only by these arguments). odt: output dtype "bf16" | "fp32".
    out_nt0 / out_Nt_full (X2, the fused reduce-scatter's steps): the output's first column tile and row width in tiles
    when they differ from the weight's (nt0 / Nt_full; default: the same). w_runs (strips only): the weight columns
    this program computes, as [(first weight column tile, width)] runs in output order (default: [(nt0, Nt)]); a core's
    columns may span several runs (more in1 segments).
    rem (F2, AMM_2D_REM): pcn = q x sw + rem with one-row subblocks: every subblock row is q sw-wide subblocks plus one
    rem-wide remainder subblock (mm2d_compute.cpp AMM_REM_W). The output CB keeps an sw-wide slot per subblock, so the
    writers (unchanged kernels) get the remainder as a padded last subblock on every core: last width rem, skip sw - rem.
    tr (PF, TT1-5): the transposed orientation. Block (x = N block, y = M block) runs on core (y, x): M over the grid
    columns (up to 11), N over the rows (up to 10); grid = the physical (columns, rows) used = (M blocks, N blocks).
    The NoC of every physical position is kept (DESIGN.md 2.4 "Transposed orientation"): the in0 senders sit in row 0
    and read the activation on NoC0 (row-0 readers: their responses run along the doors' own rows and down the readers'
    own columns), multicasting down their column from NoC0's start corner; the in1 senders sit in column 0 and read
    the weight on NoC1 (column 0's NoC1 path), multicasting along their row from NoC1's far corner, and write the
    output on NoC1; every other core writes on NoC1 and takes in0 on NoC0 (K1 on every core).
    nob (PF, AMM_NOB): output blocks of pcm rows per core along M, computed one after the other in this program (a core
    covers nob x pcm rows); each block's output is written during the next block's K loop (kernels/amm_ob_wr.h), so only
    the last block's writes are the program's tail. automatmul's in0 sender, >= 3 K blocks (L1 accumulation), >= 2 grid
    rows (the in1 senders' own blocks are all inside the tensor).
    nobw (PF, AMM_NOBW): also output blocks of pcn columns per core along N (a core covers nobw x pcn columns; block
    order M-major as tt-metal's bh / bw loops); the in1 sender gets one strip-segment list per N block."""
    NF = Nt_full or Nt
    sh, sw = sub
    assert Kt % ibw == 0 and pcm % sh == 0 and (pcn % sw == 0 if not rem else (pcn % sw == rem and sh == 1))
    nsw = cdiv(pcn, sw)  # subblock columns per core (the remainder subblock counts as one)
    pair = is_pair(act)
    assert not pair or (pcn % 2 == 0 and sw % 2 == 0 and nt0 % 2 == 0 and Nt % 2 == 0 and NF % 2 == 0), (pcn, sw, nt0, Nt)
    assert not (rem and pair and rem % 2), rem
    q = 2 if pair else 1  # computed columns per output column
    nbx, nby = cdiv(Nt, pcn * nobw), cdiv(Mt, pcm * nob)
    nobt = nob * nobw  # output blocks per core
    gx, gy = grid
    assert (nby <= gx and nbx <= gy) if tr else (nbx <= gx and nby <= gy), (nbx, nby, grid, tr)
    num_blocks = Kt // ibw
    l1acc_en = bool(l1acc) and num_blocks > 2
    d32 = bool(dst_fp32) or odt == "fp32"  # ISR-7 (_hw.dst_fp32): the partials in the Dst's format
    in0_tb, out_tb, int_tb = dt_tile_bytes(idt, 32), out_tile_bytes(32, odt), (4096 if d32 else 2048)  # (idt: the activation's dtype)
    in1_tb = w_tb or TILE_BYTES[w_dtype]
    assert in1_tb % 64 == 0, "tile size not DRAM aligned: the aligned-stride CB logic is not ported"
    dbuf = 2 if num_blocks > 1 else 1
    nslot1 = in1_slots(num_blocks) if in1 == "strips" and read_ahead else dbuf
    # in0 slots: 3 lets automatmul's in0 sender read block k + 1 while it multicasts block k (as the in1 sender)
    in0_kind = in0_kind or in0_sender_kind(pcm, fidelity)
    assert nobt == 1 or (in0_kind == "amm" and num_blocks >= 3 and (nby >= 2 or nob == 1) and l1acc_en
                         and in1 == "strips"), (nob, nobw, in0_kind, num_blocks, nby)
    nslot0 = in1_slots(num_blocks) if in0_kind == "amm" else dbuf
    if nslot0 > dbuf and (pcm * ibw * nslot0 * in0_tb + pcn * ibw * nslot1 * in1_tb + pcm * pcn * (out_tb // q + 4096)
                          + pcm * (nsw * sw - pcn) * (out_tb // q) > cb_budget):  # + the output CB's padded slots (VOC)
        nslot0 = dbuf
    co = probe_coords(device)
    noc0 = lambda x, y: co[(x, y)][:2]

    # --- core sets (logical x = N blocks, y = M blocks)
    xe, ye = nbx - 1, nby - 1
    split_half = nbx > 2 and nby > 1
    # every interior core writes its output on NoC1 (its in0 receiver on NoC0), not only the right half: the left half's
    # NoC0 writes queued behind the weight senders' NoC0 DRAM traffic (MEAS_dm s1 / s8; measured on p03t06, same plans:
    # k512 M=2048 93.1 -> 70.2 us, gdn_out M=2048 130.0 -> 120.5, lm_head M=1024 311 -> 294, no point slower by more
    # than 0.6 %; the split halves are in DESIGN.md 3). Row 0 and column 0 keep writing on NoC0.
    half = 0 if split_half else nbx - 1
    sx = 0  # in0 sender column
    if tr:
        # physical core of block (x, y) = (y, x): in0 senders in row 0, in1 senders in column 0; one receiver kernel per
        # operand (the in1 receiver-writers on NoC1 everywhere but column 0, the in0 receivers on NoC0 everywhere but row 0)
        P = lambda x, y: (y, x)
        all_cores = _crs((0, 0, ye, xe))
        in0_sender = _crs((0, 0, ye, 0))
        in1_sender = _crs((0, 0, 0, xe))
        in1_recv = _crs((1, 0, ye, xe))
        in0_recv = _crs((0, 1, ye, xe))
        other = None
        w0 = lambda x: True
    else:
        P = lambda x, y: (x, y)
        all_cores = _crs((0, 0, xe, ye))
        in1_sender = _crs((0, 0, xe, 0))
        # the in0 senders in column 0 (an east-column sender, W1's AMM_2D_IN0_EAST, was slower on wide N: DESIGN.md 3)
        w0 = lambda x: x <= half
        in0_sender = _crs((0, 0, 0, ye))
        in0_recv = _crs((1, 0, xe, 0), (1, 1, half, ye))  # top row except corner + left half
        in1_recv = _crs((0, 1, 0, ye), (1, 1, half, ye))  # left column except corner + left half
        other = _crs((half + 1, 1, xe, ye)) if split_half else None
    SEM_IN0_S, SEM_IN0_R, SEM_IN1_S, SEM_IN1_R = 0, 1, 2, 3

    # --- padding of the last row / column of blocks (factory lines 3022-3039)
    rows_last = Mt - (nby - 1) * nob * pcm  # rows of a last-grid-row core (nob blocks of pcm rows each, the last partial)
    valid_last = cdiv(rows_last, pcm)  # its blocks with rows inside the tensor
    last_pcm = rows_last - (valid_last - 1) * pcm
    cols_last = Nt - (nbx - 1) * nobw * pcn  # columns of a last-grid-column core (nobw blocks of pcn, the last partial)
    validw_last = cdiv(cols_last, pcn)
    last_pcn = cols_last - (validw_last - 1) * pcn
    last_bh, last_bw = last_pcm, last_pcn  # out_block == per-core block
    last_nz_sb_h, last_nz_sb_w = cdiv(last_bh, sh), cdiv(last_bw, sw)
    last_sb_h = last_bh % sh or sh
    last_sb_w = last_bw % sw or sw
    skip_sub_addr = out_tb * (sw - last_sb_w) // q
    skip_w = (sw * sh) * (nsw - last_nz_sb_w) // q
    skip_h = (pcm // sh - last_nz_sb_h) * (pcn * sh) // q
    # output geometry (writers): SwiGLU halves every output width / stride along N (o-prefixed); the in1 read keeps pcn
    NFo, swo, pcno = (out_Nt_full or NF) // q, sw // q, pcn // q
    # output CB tiles per row of the core's block: one sw-wide slot per subblock (the remainder's slot is padded)
    pcno_cb = nsw * sw // q
    # every core's last subblock of a row (all but the last grid column; that one keeps its padding args above)
    rem_wb = (nsw, nsw, rem // q, out_tb * (sw - rem) // q, 0) if rem else (pcn // sw, pcn // sw, swo, 0, 0)
    ont0 = nt0 if out_nt0 is None else out_nt0

    # --- compile-time args
    in0_s_ct = (
        [
            1,
            Kt,
            ibw,
            pcm * Kt,
            ibw,
            pcm,
            pcm * ibw,
            0,
            0,
            0,
            0,
            0,
            num_blocks,
            1,
            1,
            SEM_IN0_S,
            SEM_IN0_R,
            nbx - 1,
            nbx - 1,
            Mt * Kt,
            1,
            1,
            0,
            0,
            0,
            1,
            0,
            0,
        ]
        + _ta(a)
        + [0, 0]
        + [0]
    )
    in1_s_ct = (
        [
            1,
            NF,
            ibw * NF,
            pcn,
            pcn,
            ibw,
            pcn * ibw,
            num_blocks,
            nobw,
            nob,
            SEM_IN1_S,
            SEM_IN1_R,
            nby - 1,
            nby - 1,
            Kt * NF,
            1,
            1,
            0,
            0,
            1,
            NFo,
            swo,
            sh * NFo,
            pcno,
            pcm * NFo,
            swo,
            sh,
            swo * sh,
            Mt * NFo,
            0,
            0,
            0,
            0,
        ]
        + _ta(w)
        + [0, 0]
        + _ta(out)
    )
    in0_r_ct = [ibw * pcm, num_blocks, nobw, nob, SEM_IN0_S, SEM_IN0_R, 1, 0]
    in1_r_ct = [
        pcn * ibw,
        num_blocks,
        nobw,
        nob,
        SEM_IN1_S,
        SEM_IN1_R,
        1,
        1,
        NFo,
        swo,
        sh * NFo,
        pcno,
        pcm * NFo,
        swo,
        sh,
        swo * sh,
        Mt * NFo,
        0,
        0,
    ] + _ta(out)
    comp_ct = [
        ibw,
        pcm // sh,
        pcm * ibw,
        sh * ibw,
        pcn // sw,
        pcn * ibw,
        pcn,
        num_blocks,
        1,
        1,
        sh,
        sw,
        sh * sw,
        1,
        pcm * pcn,
        0,
        0,
        0,
    ]
    comp_ct[4] = nsw

    in0_s_def = [] if in0_recv.num_cores() else [("SKIP_MCAST", "1")]
    in1_s_def = (
        ([] if in1_recv.num_cores() else [("SKIP_MCAST", "1")])
        + ([("IN1_STRIPS", "1")] if in1 == "strips" else [])
        + ([("IN1_KPERM", str(kt8)), ("IN1_KPERM_R", str(kr))] if in1 == "strips" and kt8 else [])
    )
    comp_def = ([("FP32_DEST_ACC_EN", "1")] if (dst_fp32 or odt == "fp32") else []) + \
        ([("PACKER_L1_ACC", "1")] if l1acc_en else [])  # ISR-7: the define only with the fp32 Dst

    # --- runtime args
    rt_in0_s, rt_in0_r, rt_in0_ro = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    rt_in1_s, rt_in1_r, rt_in1_ro = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    waddr = w.buffer_address()
    slots = []  # (kernel role, x, y, arg index, 'a' | 'o'): tensor addresses, patched on program reuse

    runs = w_runs or [(nt0, Nt)]
    assert sum(w for _, w in runs) == Nt, (runs, Nt)

    def wcols(c0, c1):
        """program columns [c0, c1) (0-based) -> weight column runs [(w0, w1)]"""
        out, at = [], 0
        for r0, rw in runs:
            lo, hi = max(c0, at), min(c1, at + rw)
            if lo < hi:
                out.append((r0 + lo - at, r0 + hi - at))
            at += rw
        return out

    def segments(x):
        seg = []
        for n0, n1 in (wcols(x * pcn, min(Nt, (x + 1) * pcn)) if x * pcn < Nt else []):
            for s in sorted(strips, key=lambda s: s.c0):  # column order (strips are listed bank by bank)
                lo, hi = max(n0, s.c0), min(n1, s.c0 + s.w)
                if s.w and lo < hi:
                    seg += [s.bank, waddr + (s.off_tiles + lo - s.c0) * in1_tb, s.row_stride or s.w * in1_tb, hi - lo]
        assert sum(seg[3::4]) == max(0, min(Nt, (x + 1) * pcn) - x * pcn)
        return [len(seg) // 4] + seg

    # Every in1 sender's segment list is padded to the program's longest (IN1_MAXSEG, a define), so the per-core
    # runtime-arg counts follow from the compiled program. The generic_op program cache does not key on per-core
    # arg counts: two N-chunks with equal compile-time args but different per-core segment counts shared a cache
    # entry, and the hit wrote past the cached runtime-arg regions (TT_FATAL "Index 30 is larger than runtime args
    # size 30", then a device hang).
    # one list per (core column, N block): segs[x][bw] = the columns of block x * nobw + bw
    segs = [[segments(x * nobw + bw) for bw in range(nobw)] for x in range(nbx)] if in1 == "strips" else []
    maxseg = max((sg[0] for sx_ in segs for sg in sx_), default=0)
    if segs:
        in1_s_def = in1_s_def + [("IN1_MAXSEG", str(maxseg)), ("IN1_NSLOT", str(nslot1))]
        # PF: the read-ahead sender issues block k + 1 before block k's barrier when its slot is free (per-block trids;
        # _cost2d IN1_EARLY prices it; AMM_2D_IN1_EARLY=0 restores the after-barrier issue)
        if nslot1 > 2 and os.environ.get("AMM_2D_IN1_EARLY", "1") == "1":
            in1_s_def = in1_s_def + [("AMM_IN1_EARLY", "1")]
        # 2D_WVC=bank (A/B only): strip reads on the 1D readers' request VC rule (_mode1d.strip_vcs; DESIGN.md 2.18 L1).
        # Not the default: neutral on the 2D in1 senders (exabox 234693, 9 configs within 0.2 %), and program_2d also
        # builds _ccl's fused programs, whose other streams' VCs have not been checked against it
        from ._mode1d import strip_vcs

        vc = strip_vcs() if _debug.get("2D_WVC") == "bank" else None
        if vc is not None:
            in1_s_def = in1_s_def + [("AMM_IN1_VCMAP", str(sum((vc[b] & 3) << (2 * b) for b in range(8))))]
    perm_def = [("AMM_OUT_PERM_WB", str(out_perm))] if out_perm else []
    if out.memory_config().buffer_type == ttnn.BufferType.DRAM:  # ISR-7: banks 4-7 on VC 3 on NoC1 (DESIGN 2.24)
        perm_def = perm_def + [("AMM_OUT_WVC", "1")]
    in1_s_def = in1_s_def + perm_def
    # the in1 receiver-writer: tt-metal's (own copy, kernels/tt_mm2d_in1_receiver_writer.cpp), or automatmul's
    # variant that permutes the output columns
    in1_r_src = os.path.join(KDIR, "mm2d_in1_receiver_writer.cpp") if out_perm else \
        os.path.join(KDIR, "tt_mm2d_in1_receiver_writer.cpp")
    nob_def = []
    if nobt > 1:
        # PF: interleaved writers (amm_ob_wr.h): automatmul's receiver-writer, and the in1 sender's own writes; AMM_OB_Q
        # subblocks after each K block drain the previous block within (K blocks - 1) handshakes
        nsub = (pcm // sh) * nsw
        nob_def = [("AMM_NOB", str(nobt)), ("AMM_NOBW", str(nobw)), ("AMM_OB_NSUBH", str(pcm // sh)),
                   ("AMM_OB_Q", str(cdiv(nsub, num_blocks - 1)))]
        in1_r_src = os.path.join(KDIR, "mm2d_in1_rw_ob.cpp")
        in1_s_def = in1_s_def + nob_def

    for y in range(nby):
        for x in range(nbx):
            px, py = P(x, y)  # the physical core of block (x, y)
            # in0 (NOC1: mcast start/end swapped)
            if x == sx:
                if tr:  # down the sender's column on NoC0: start = the top (NoC0's start corner), end = the bottom
                    st, en = noc0(y, min(1, xe)), noc0(y, xe)
                else:  # along the row on NoC1: start = the east end of the receivers, end = the west end
                    st, en = noc0(xe, y), noc0(min(1, xe), y)
                slots.append(("in0_s", px, py, 0, "a"))
                rt_in0_s[px][py] = [
                    a.buffer_address(),
                    (mt0 + nob * pcm * y) * Kt,
                    st[0],
                    st[1],
                    en[0],
                    en[1],
                    rows_last if y == ye else nob * pcm,
                    0,
                ]
            else:
                snd = noc0(*P(sx, y))
                (rt_in0_r if (w0(x) or y == 0) else rt_in0_ro)[px][py] = [snd[0], snd[1]]
            # in1 (NOC0)
            out_start = (ont0 + x * nobw * pcn) // q + (mt0 + y * nob * pcm) * NFo
            validw = validw_last if x == xe else nobw
            if y == 0:
                if tr:  # along the sender's row on NoC1: start = the east end, end = the west end
                    st, en = noc0(ye, x), noc0(min(1, ye), x)
                else:  # down the column on NoC0 from its start corner
                    st, en = noc0(x, min(1, ye)), noc0(x, ye)
                args = [waddr, nt0 + pcn * nobw * x, st[0], st[1], en[0], en[1], 0, out.buffer_address(), out_start]
                if x == xe:
                    args += [last_bw, pcm // sh, sh, 0, nsw, last_nz_sb_w, last_sb_w // q, skip_sub_addr, skip_w]
                else:
                    args += [pcn, pcm // sh, sh, 0, *rem_wb]
                args += [0, 0, validw]  # bias addr, bias start, N blocks inside the tensor (last_num_blocks_w_dim)
                if in1 == "strips":
                    for sg in segs[x]:
                        args += sg + [0] * (4 * maxseg - (len(sg) - 1))
                if nobt > 1:  # the full N blocks' last subblock column (amm_ob_wr.h)
                    args += list(rem_wb[1:4])
                rt_in1_s[px][py] = args
                slots.append(("in1_s", px, py, 7, "o"))
            else:
                snd = noc0(*P(x, 0))
                args = [snd[0], snd[1], out.buffer_address(), out_start]
                hb = (pcm // sh, last_nz_sb_h, last_sb_h, skip_h) if y == ye else (pcm // sh, pcm // sh, sh, 0)
                wb = (nsw, last_nz_sb_w, last_sb_w // q, skip_sub_addr, skip_w) if x == xe else rem_wb
                args += list(hb) + list(wb) + [valid_last if y == ye else nob, validw]
                if nobt > 1:  # mm2d_in1_rw_ob.cpp: the full N blocks' last subblock column
                    args += list(rem_wb[1:4])
                (rt_in1_r if w0(x) else rt_in1_ro)[px][py] = args
                slots.append(("in1_r" if w0(x) else "in1_ro", px, py, 2, "o"))

    rd, wr = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1  # BH: preferred DRAM read / write NOCs
    # NoC per kernel: (in0 sender, in1 sender, in1 receiver-writers, in0 receivers). Transposed: every physical position
    # keeps its NoC, so the operands swap NoCs (in0 reads / multicasts on NoC0, in1 reads / multicasts / writes on NoC1)
    n_in0s, n_in1s, n_in1r, n_in0r = (rd, wr, wr, rd) if tr else (wr, rd, rd, wr)
    dm = lambda proc, noc: ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)
    R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    FP = ttnn.KernelDescriptor.SourceType.FILE_PATH
    in1_names = [("cb_in1", 1), ("cb_bias", 3), ("cb_out", 4)]
    roles = ["in0_s", "in1_s"]
    ks = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "mm2d_in0_sender.cpp")
            if in0_kind == "amm"
            else os.path.join(KDIR, "tt_mm2d_in0_sender.cpp"),
            source_type=FP,
            core_ranges=in0_sender,
            compile_time_args=in0_s_ct[:28] + [int(a.memory_config().buffer_type == ttnn.BufferType.DRAM)]
            if in0_kind == "amm"
            else in0_s_ct,
            runtime_args=rt_in0_s,
            defines=in0_s_def + [("IN0_NSLOT", str(nslot0))] + (in0_amm_defines() if in0_kind == "amm" else [])
            + nob_def[:2],
            named_compile_time_args=[("cb_in0", 0), ("cb_in0_sharded", 2), ("cb_sparsity", 6), ("num_active", 0)],
            config=dm(R1, n_in0s),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "mm2d_in1_sender_writer.cpp"),
            source_type=FP,
            core_ranges=in1_sender,
            compile_time_args=in1_s_ct,
            runtime_args=rt_in1_s,
            defines=in1_s_def,
            named_compile_time_args=in1_names + [("cb_sparsity", 7), ("num_active", 0)],
            config=dm(R0, n_in1s),
        ),
    ]
    if in1_recv.num_cores():
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=in1_r_src,
                source_type=FP,
                core_ranges=in1_recv,
                compile_time_args=in1_r_ct,
                runtime_args=rt_in1_r,
                defines=perm_def + nob_def,
                named_compile_time_args=in1_names,
                config=dm(R0, n_in1r),
            )
        )
        roles.append("in1_r")
    if in0_recv.num_cores():
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "tt_mm2d_in0_receiver.cpp"),
                source_type=FP,
                core_ranges=in0_recv,
                compile_time_args=in0_r_ct,
                runtime_args=rt_in0_r,
                named_compile_time_args=[("cb_in0", 0)],
                config=dm(R1, n_in0r),
            )
        )
        roles.append("in0_r")
    if other is not None:
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=in1_r_src,
                source_type=FP,
                core_ranges=other,
                compile_time_args=in1_r_ct,
                runtime_args=rt_in1_ro,
                defines=perm_def + nob_def,
                named_compile_time_args=in1_names,
                config=dm(R0, wr),
            )
        )
        roles.append("in1_ro")
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=os.path.join(KDIR, "tt_mm2d_in0_receiver.cpp"),
                source_type=FP,
                core_ranges=other,
                compile_time_args=in0_r_ct,
                runtime_args=rt_in0_ro,
                named_compile_time_args=[("cb_in0", 0)],
                config=dm(R1, rd),
            )
        )
        roles.append("in0_ro")
    cc = ttnn.ComputeConfigDescriptor()
    cc.math_fidelity, cc.fp32_dest_acc_en, cc.dst_full_sync_en, cc.math_approx_mode = FID[fidelity], d32, False, False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    if d32:
        modes[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    ks.append(
        ttnn.KernelDescriptor(
            # automatmul's reduced copy of tt-metal's kernel with the mm_fast.h inner loop (DESIGN.md 2.8)
            kernel_source=os.path.join(KDIR, "mm2d_compute.cpp"),
            source_type=FP,
            core_ranges=all_cores,
            compile_time_args=comp_ct,
            defines=comp_def + [("AMM_FAST_MM", "1")] + act_defines(act) + nob_def[:1]
            + ([("AMM_REM_W", str(rem))] if rem else [])
            # AMM_2D_FASTBLK (W4; default on: measured -0.4 to -2.1 %, never slower, 18 points): no per-K-block partials handshake in mm2d_compute.cpp (L1-acc path)
            + ([("AMM_FASTBLK", "1")] if os.environ.get("AMM_2D_FASTBLK", "1") == "1" else []),
            named_compile_time_args=[
                ("cb_in0", 0),
                ("cb_in1", 1),
                ("cb_bias", 3),
                ("cb_out", 4),
                ("cb_intermed0", 5),
                ("cb_in0_transposed", 10),
                ("bias_ntiles", pcn),
            ],
            runtime_args=ttnn.RuntimeArgs(),
            config=cc,
        )
    )

    fmt = lambda i, df, ps: ttnn.CBFormatDescriptor(buffer_index=i, data_format=df, page_size=ps)
    cbs = [
        ttnn.CBDescriptor(
            total_size=pcm * ibw * nslot0 * in0_tb,
            core_ranges=all_cores,
            format_descriptors=[fmt(0, odt_ttnn(idt), in0_tb)],
        ),
        ttnn.CBDescriptor(
            total_size=pcn * ibw * nslot1 * in1_tb,
            core_ranges=all_cores,
            format_descriptors=[fmt(1, w_dtype, in1_tb)],
        ),
        ttnn.CBDescriptor(
            total_size=pcm * pcno_cb * out_tb, core_ranges=all_cores, format_descriptors=[fmt(4, odt_ttnn(odt), out_tb)]
        ),
        ttnn.CBDescriptor(
            total_size=pcm * pcn * int_tb, core_ranges=all_cores, format_descriptors=[fmt(5, ttnn.float32 if d32 else ttnn.bfloat16, int_tb)]
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(4)]
    l1 = sum(c.total_size for c in cbs)
    info = dict(
        nbx=nbx,
        nby=nby,
        cores=nbx * nby,
        l1_kb=round(l1 / 1024),
        l1acc_en=l1acc_en,
        num_blocks=num_blocks,
        kernel_ranges=sum(len(k.core_ranges.ranges()) for k in ks),
        tr=bool(tr),
        nob=nob,
        nobw=nobw,
    )
    info["addr_slots"] = [(roles.index(r), x, y, i, t) for r, x, y, i, t in slots]
    return ttnn.ProgramDescriptor(kernels=ks, semaphores=sems, cbs=cbs), info

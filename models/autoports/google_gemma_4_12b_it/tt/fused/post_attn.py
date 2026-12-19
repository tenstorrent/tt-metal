"""Fused decode post-attention program (one generic_op per layer, both chips of the p300 mesh).

  attn[B, nh*hd/2] -> O (row-parallel) -> all-reduce -> post-attn RMSNorm -> + residual
  -> pre-ff RMSNorm (gamma folded into Wg/Wu, 1/rms applied to the gate/up outputs) -> gate/up -> gelu_tanh(g)*u
  -> down (row-parallel) -> all-reduce -> post-ff RMSNorm -> + residual -> * layer_scalar

Cores (logical, p300c 11x10 grid):
  24 workers: 3 per DRAM bank in the bank's row, east of its NOC0-optimal core (x 0..2 and 7..9). Worker w owns
     hidden columns 5w..5w+4 (O and down) and intermediate column pairs 10w..10w+9 (gate/up); its weight slices
     for the three stages are one contiguous stream from its bank.
  F (10, 4): reads the attention rows and multicasts them; chip-to-chip half of both all-reduces (fabric).
  R (10, 5): sums the workers' sum-of-squares partials and multicasts 1/rms (three rounds).
Exchanges: partial rows -> F staging -> fabric -> peer F -> peer workers read their columns; x1 all-gather and
h all-to-all are worker multicasts into every worker's CB plus one semaphore increment per worker.
Only rows < B of each tile travel in the all-reduces (B <= 16): the workers stage and read them compactly (ARR rows
per face), so a B=1 all-reduce moves 7.7 KB instead of 123 KB (~4.5 us of link time at th=16).

Ordering facts the kernels rely on (all CB/semaphore state is program-local and re-initialised per launch):
- workers write into other workers' cb_x (x1) only after all-reduce 1, i.e. after every worker has finished O and
  started (a worker's partials are part of the all-reduce); same for h into cb_a after all workers' gate/up input
  was gathered, which happens after their O stage completed.
- the peer chip writes into this chip's F cb_a only after this F incremented the peer's global ready semaphore,
  which happens after F's multicast from cb_a completed.
- ALIGN (GEMMA4_P4_ALIGN): the hub releases the workers' O stage (sem_in0) only once the peer's ready arrived, i.e.
  both chips started this P4. The chips then reach both all-reduces together. Unaligned, the start offset between the
  chips (~12 us, set at the step start) persists through every layer: each all-reduce lands while the peer is
  still in an earlier stage, and its transfer slows (~10 us instead of ~2.5). One chip waits ~20 us at AR1, the
  other at AR2. The leading chip's readers keep filling the weight ring while it waits.
"""
import os
import struct

import torch

import ttnn

ALIGN = os.environ.get("GEMMA4_P4_ALIGN", "0") == "1"  # measured neutral (P4 alone and in the model)

from .smm import TILE_BYTES, bank_workers, crs

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"

# Workers per DRAM bank (5: 40 workers own 3 hidden columns and 6 gate/up pairs each; 3: 24 workers, 5 and 10). One
# core unpacks a bfp8 weight tile in ~64 cycles (~23 GB/s), so 24 workers consume weights only as fast as DRAM
# delivers them and every exchange wait between stages is lost; 40 leave compute headroom for the ring to fill.
PER_BANK = int(os.environ.get("GEMMA4_PER_BANK", "3"))
NW, KTX, KTH = 8 * PER_BANK, 120, 240
NC, NP = KTX // NW, KTH // NW
assert NC * NW == KTX and NP * NW == KTH
RECT = ((0, 0), (9, 9))
F_CORE = (10, 4)
R_CORE = (10, 5)
G_CORE = (10, 6)
# x1 / h multicasts split over both NoCs (a second gather kernel on G's NCRISC, NOC0): -0.17 to -0.21 ms/step, but
# hung once served (val22: the NOC0 half stuck mid-multicast on one chip); off by default
GSPLIT = os.environ.get("GEMMA4_P4_GSPLIT", "0") == "1"
# F sends the all-reduce packets alternately over two fabric connections (Ethernet links 0 and 1): the same bytes and
# the same per-packet semaphore increments, half the link time per all-reduce (123 KB at B=16 took ~4.6 us on one link)
P4_2LINK = os.environ.get("GEMMA4_P4_2LINK", "0") == "1"

(
    CB_A,
    CB_W,
    CB_X,
    CB_OUT,
    CB_REM,
    CB_XRES,
    CB_GAM,
    CB_O,
    CB_SQ,
    CB_PSUM,
    CB_RINV,
    CB_X1S,
    CB_X1B,
    CB_GU,
    CB_H,
    CB_XO,
    CB_XOB,
    CB_ONES,
    CB_PROF,
    CB_PRE,
) = range(20)
(
    SEM_IN0,
    SEM_REM,
    SEM_RINV,
    SEM_X,
    SEM_H,
    SEM_FG,
    SEM_RD,
    SEM_GO,
    SEM_RP,
    SEM_XG,
    SEM_HG,
    SEM_RG,
    SEM_SF,
    SEM_GH,
) = range(14)


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def workers(per_bank=None):
    """per_bank: default PER_BANK (P1/P4); the LM head and embedding keep 3 (their weight cache layout)."""
    bw = bank_workers(per_bank or PER_BANK, mode="row", xmax=RECT[1][0])
    ws, banks = [], []
    for b in range(8):
        for c in bw[b]:
            ws.append(c)
            banks.append(b)
    (x0, y0), (x1, y1) = RECT
    assert all(x0 <= c[0] <= x1 and y0 <= c[1] <= y1 for c in ws)
    return ws, banks


def _col_tiles(w, n):
    """column-tile n of w [K, N] as a [K, 32] stack of K/32 tiles (k order)."""
    return w[:, n * 32 : (n + 1) * 32]


def stage_seqs(wo, wg, wu, wd):
    """Per worker: (O seq, GU seq, D seq), each a [tiles*32, 32] tall stack in consumption order."""
    out = []
    for w in range(NW):
        o = torch.cat([_col_tiles(wo, n) for n in range(NC * w, NC * w + NC)])
        gu = torch.cat([torch.cat([_col_tiles(wg, p), _col_tiles(wu, p)]) for p in range(NP * w, NP * w + NP)])
        d = torch.cat([_col_tiles(wd, n) for n in range(NC * w, NC * w + NC)])
        out.append((o, gu, d))
    return out


def bank_stack(seqs, banks):
    """seqs: one tall [t*32, 32] per worker -> [tiles_per_bank*32, 256] (bank b in column block b) and per-worker
    tile offsets inside the bank."""
    per_bank = [0] * 8
    offs = []
    for s, b in zip(seqs, banks):
        offs.append(per_bank[b])
        per_bank[b] += s.shape[0] // 32
    tpb = max(per_bank)
    out = torch.zeros(tpb * 32, 8 * 32, dtype=seqs[0].dtype)
    for s, b, t in zip(seqs, banks, offs):
        out[t * 32 : t * 32 + s.shape[0], b * 32 : (b + 1) * 32] = s
    return out, offs, tpb


def upload_bank_stacked(mesh, per_chip, dtype, tpb):
    """per_chip: list (one per mesh device) of [tpb*32, 256] host tensors -> WIDTH_SHARDED DRAM over the 8 banks."""
    dram_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_grid, [tpb * 32, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    host = torch.stack(per_chip)  # [n_dev, tpb*32, 256]
    t = ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
    t = ttnn.to_device(t, mesh, memory_config=mem)
    return t


class PostAttnWeights:
    """Device weights of one layer's post-attention part, both chips."""

    def __init__(self, mesh, lw_per_chip, cfg, layer, wdtype=ttnn.bfloat8_b):
        ws, banks = workers()
        self.wdtype = wdtype
        self.kto = lw_per_chip[0]["wo"].shape[0] // 32
        s = lw_per_chip[0]["layer_scalar"]
        self.layer_scalar = s
        stacks = {"o": [], "gu": [], "d": []}
        offs = None
        for lw in lw_per_chip:
            seqs = stage_seqs(lw["wo"], lw["wg"], lw["wu"], lw["wd"])
            per = {}
            for si, key in enumerate(("o", "gu", "d")):
                st, of, tpb = bank_stack([q[si] for q in seqs], banks)
                stacks[key].append(st)
                per[key] = (of, tpb)
            offs = per
        self.offs = {k: v[0] for k, v in offs.items()}
        self.tpb = {k: v[1] for k, v in offs.items()}
        self.w = {k: upload_bank_stacked(mesh, stacks[k], wdtype, self.tpb[k]) for k in stacks}
        # gammas: [32, 2*3840] rows replicated: post-attn gamma | post-ff gamma * layer_scalar (same on both chips)
        self._mesh = mesh
        self._g = torch.cat([lw_per_chip[0]["post_attn_norm"], lw_per_chip[0]["post_ff_norm"] * s])
        self._gam = {}

    def gam(self, th):
        """[th, 2*3840] rows replicated (post-attn gamma | post-ff gamma * layer_scalar), [th, 32] tiles."""
        if th not in self._gam:
            self._gam[th] = ttnn.from_torch(
                self._g[None].expand(th, -1).contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                tile=ttnn.Tile([th, 32]),
                device=self._mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self._mesh),
            )
        return self._gam[th]


def weight_segments(W, i, tb, bt, full=True):
    """Worker i's weight stream as (byte address inside its bank, blocks of bt tiles) segments: O, gate/up, down."""
    kto = W.kto
    segs = [(W.w["o"].buffer_address() + W.offs["o"][i] * tb, NC * kto // bt)]
    if full:
        segs += [
            (W.w["gu"].buffer_address() + W.offs["gu"][i] * tb, 2 * NP * KTX // bt),
            (W.w["d"].buffer_address() + W.offs["d"][i] * tb, NC * KTH // bt),
        ]
    return segs


def ring_geometry(wdtype, block_tiles=20, num_bufs=12):
    tb = TILE_BYTES[wdtype]
    block_bytes = block_tiles * tb
    pages = 1
    while block_bytes // pages > 16384 or block_bytes % pages or (block_bytes // pages) % 16:
        pages += 1
    return tb, block_tiles, num_bufs, block_bytes // pages, pages


def build_program(
    mesh,
    W: PostAttnWeights,
    attn,
    xres,
    xo,
    xob,
    batch,
    ready_sem,
    full=True,
    block_tiles=20,
    num_bufs=12,
    fidelity=ttnn.MathFidelity.HiFi2,
    layer_scalar=None,
    prof=None,
    th=32,
    pre=None,
    ring_blocks=None,
    pre_in=None,
):
    """th: activation tile height (rows per tile, >= batch): 1, 2, 4, 8, 16 or 32.
    ring_blocks: weight ring size in blocks (default num_bufs); num_bufs - 1 reads stay in flight.
    pre: (W1, tag, k, p1_ring): preload the first k blocks of the next layer's P1 weight stream (pre_attn weights
    W1, same block geometry, a ring of p1_ring blocks) into this program's ring once its own weights are consumed
    (the ring is the first CB here and in P1: same L1 address; p4_reader.cpp PRE_OUT); the next P1 takes them
    only if it finds tag there.
    pre_in: (want, tag_block[, want2]): the previous programs left the first blocks of this program's weight stream
    in its ring under tag want, the tag at block tag_block (P1, pre_attn build_program pre), and, after them, more
    under tag want2 at block tag_block - 1 (P2, fused.attn build_program pre) (p4_reader.cpp PRE_IN)."""
    ring_blocks = ring_blocks or num_bufs
    assert th in (1, 2, 4, 8, 16, 32) and 1 <= batch <= min(th, 16)
    ws, banks = workers()
    kto = W.kto
    t16, t32 = th * 64, th * 128
    # the all-reduces carry rows < batch only (AR_ROWS=0: all th rows, the layout before)
    arr = th if os.environ.get("GEMMA4_P4_AR_ROWS", "1") == "0" else batch
    ar_bytes = KTX * arr * 64
    gam = W.gam(th)
    max_payload = int(ttnn.get_tt_fabric_max_payload_size_bytes()) // 16 * 16
    npk = (ar_bytes + max_payload - 1) // max_payload
    nrounds_ar = 2 if full else 1
    nrounds_r = 3 if full else 1
    s = W.layer_scalar if layer_scalar is None else layer_scalar
    s_bits = f32_bits(s if full else 1.0)

    tiles_o, tiles_gu, tiles_d = NC * kto, 2 * NP * KTX, NC * KTH
    if not block_tiles:
        block_tiles = next(
            b for b in (48, 40, 24, 20, 16, 12, 8) if all(t % b == 0 for t in (tiles_o, tiles_gu, tiles_d))
        )
    tb, bt, nbuf, page_bytes, pages = ring_geometry(W.wdtype, block_tiles, num_bufs)
    for t in (tiles_o, tiles_gu, tiles_d):
        assert t % bt == 0, (t, bt)

    (rx0, ry0), (rx1, ry1) = RECT
    rect = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(rx0, ry0), ttnn.CoreCoord(rx1, ry1))})
    n_rect = (rx1 - rx0 + 1) * (ry1 - ry0 + 1)
    wcrs = crs(ws)
    fcrs, rcrs, gcrs = crs([F_CORE]), crs([R_CORE]), crs([G_CORE])
    rect_f = rect.merge(fcrs).merge(gcrs)
    rect_fr = rect_f.merge(rcrs)
    rect_r = rect.merge(rcrs)
    v = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    m0, m1 = v((rx0, ry0)), v((rx1, ry1))
    fv, rv, gv = v(F_CORE), v(R_CORE), v(G_CORE)
    wv = [v(c) for c in ws]

    tdesc = ttnn.TileDescriptor(th, 32)

    def cbd(cb_id, dtype, page, ntiles, cores, tiny=True):
        if tiny and page in (2048, 4096):  # activation tile: [th, 32]
            page = t16 if page == 2048 else t32
            fmt = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page, tile=tdesc)
        else:
            fmt = ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=page * ntiles, core_ranges=cores, format_descriptors=[fmt])

    bf, f32 = ttnn.bfloat16, ttnn.float32
    assert pre is None or pre[3] <= ring_blocks
    cbs = [
        cbd(CB_W, W.wdtype, tb, bt * ring_blocks, wcrs, tiny=False),  # first: at the L1 address of the next P1's ring
        cbd(CB_A, bf, 2048, KTH, rect_f),
        cbd(CB_X, bf, 2048, KTX, rect_fr),
        cbd(CB_OUT, bf, 2048, NC, wcrs),
        cbd(CB_REM, bf, 2048, NC, wcrs),
        cbd(CB_XRES, f32, 4096, NC, wcrs),
        cbd(CB_GAM, bf, 2048, 2 * NC, wcrs),
        cbd(CB_O, f32, 4096, NC, wcrs),
        cbd(CB_SQ, bf, 2048, NC, wcrs),
        cbd(CB_PSUM, bf, 2048, 1, wcrs),
        cbd(CB_RINV, f32, 4096, 1, rect_r),
        cbd(CB_X1S, f32, 4096, NC, wcrs),
        cbd(CB_X1B, bf, 2048, NC, wcrs),
        cbd(CB_GU, f32, 4096, 2, wcrs),
        cbd(CB_H, bf, 2048, NP, wcrs),
        cbd(CB_XO, f32, 4096, NC, wcrs),
        cbd(CB_XOB, bf, 2048, NC, wcrs),
        cbd(CB_ONES, bf, 2048, 1, wcrs, tiny=False),
        cbd(CB_PROF, ttnn.uint32, 256, 1, wcrs.merge(fcrs).merge(gcrs).merge(rcrs), tiny=False),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=rect_fr, initial_value=0) for i in range(14)]
    if P4_2LINK:
        # a second fabric connection needs two more semaphores on F (16 per core): the ids F's kernels never use
        # leave F's core range (no kernel signals them on F: G and R multicast only to the worker rectangle)
        f_ids = {SEM_IN0, SEM_REM, SEM_RD, SEM_GO, SEM_FG, SEM_SF}
        rect_gr = rect.merge(gcrs).merge(rcrs)
        sems = [
            ttnn.SemaphoreDescriptor(id=i, core_ranges=rect_fr if i in f_ids else rect_gr, initial_value=0)
            for i in range(14)
        ]

    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    wcoords = []
    for c in wv:
        wcoords += [c.x, c.y]
    for i, c in enumerate(ws):
        segs = weight_segments(W, i, tb, bt, full)
        rd = [banks[i], (banks[i] + i) & 3, len(segs)]
        for addr, nb in segs:
            rd += [addr, nb]
        if pre_in is not None:
            rd += [pre_in[0], pre_in[2] if len(pre_in) > 2 else 0]
        if pre is not None:
            W1, tag, k, _ = pre
            addr1, nb1 = W1.stream(i, tb)
            rd += [addr1, min(k, nb1), tag]
        rd_rt[c[0]][c[1]] = rd
        wr_rt[c[0]][c[1]] = (
            [
                i,
                NC * i,
                fv.x,
                fv.y,
                rv.x,
                rv.y,
                gv.x,
                gv.y,
                m0.x,
                m0.y,
                m1.x,
                m1.y,
                n_rect,
                xres.buffer_address(),
                gam.buffer_address(),
                xo.buffer_address(),
                xob.buffer_address(),
            ]
            + wcoords
            + ([prof.buffer_address()] if prof is not None else [])
        )
        cp_rt[c[0]][c[1]] = []

    ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
    wr_ct = [
        CB_A,
        CB_X,
        CB_OUT,
        CB_REM,
        CB_XRES,
        CB_GAM,
        CB_PSUM,
        CB_RINV,
        CB_X1B,
        CB_H,
        CB_XO,
        CB_XOB,
        CB_ONES,
        CB_X1S,
        kto,
        th,
        NW,
        SEM_IN0,
        SEM_REM,
        SEM_RINV,
        SEM_X,
        SEM_H,
        SEM_FG,
        SEM_RP,
        int(full),
        CB_PROF,
        SEM_XG,
        SEM_HG,
        SEM_SF,
        NC,
        NP,
        arr,
    ]
    wr_ct += ta(xres) + ta(gam) + ta(xo) + ta(xob) + (ta(prof) if prof is not None else [])
    pdef = [("P4_PROF", "1")] if prof is not None else []
    if os.environ.get("GEMMA4_P4_ABL"):  # timing ablations only, e.g. GELU (p4_compute.cpp P4_ABL_GELU)
        pdef += [("P4_ABL_" + a, "1") for a in os.environ["GEMMA4_P4_ABL"].split(",")]
    early = os.environ.get("GEMMA4_PRE_EARLY", "1") == "1"  # p4_reader.cpp PRE_EARLY (P4 -> next P1 preload)
    rdef = pdef + ([("PRE_OUT", "1")] if pre is not None else []) + ([("PRE_IN", "1")] if pre_in is not None else [])
    rdef += [("PRE_EARLY", "1")] if (pre is not None and early) else []
    cp_ct = [
        CB_A,
        CB_W,
        CB_X,
        CB_OUT,
        CB_REM,
        CB_XRES,
        CB_GAM,
        CB_O,
        CB_SQ,
        CB_PSUM,
        CB_RINV,
        CB_X1S,
        CB_X1B,
        CB_GU,
        CB_H,
        CB_XO,
        CB_XOB,
        CB_ONES,
        kto,
        bt,
        int(full),
        s_bits,
        NC,
        NP,
    ]
    hub_ct = [CB_A, kto, SEM_IN0, SEM_RD, SEM_REM, SEM_GO, npk, nrounds_ar, CB_PROF, th] + ta(attn)
    hub_ct += ta(prof) if prof is not None else []
    hub_rt = ttnn.RuntimeArgs()
    hub_rt[F_CORE[0]][F_CORE[1]] = (
        [attn.buffer_address(), m0.x, m0.y, m1.x, m1.y, n_rect]
        + ([prof.buffer_address(), NW] if prof is not None else [0, 0])
        + [int(ttnn.get_global_semaphore_address(ready_sem)) if ALIGN else 0]
    )
    fab_ct = [CB_X, CB_A, ar_bytes, max_payload, SEM_FG, SEM_RD, SEM_GO, NW, nrounds_ar, CB_PROF, SEM_SF]
    g_ct = [CB_A, CB_X, SEM_XG, SEM_HG, SEM_X, SEM_H, NW, CB_PROF, SEM_RG, th, 0, SEM_GH]
    g_ct += ta(prof) if prof is not None else []
    g1_ct = g_ct[:10] + [1, SEM_GH] + g_ct[12:]
    if not GSPLIT:
        g_ct[10] = 2  # whole buffer from BRISC on NOC1, no NCRISC gather kernel
    g_rt = ttnn.RuntimeArgs()
    g_rt[G_CORE[0]][G_CORE[1]] = [m0.x, m0.y, m1.x, m1.y, n_rect] + (
        [prof.buffer_address(), NW + 1] if prof is not None else []
    )
    red_ct = [CB_X, CB_RINV, SEM_RP, SEM_RINV, NW, nrounds_r, CB_PROF, SEM_RG, th] + (
        ta(prof) if prof is not None else []
    )
    red_rt = ttnn.RuntimeArgs()
    red_rt[R_CORE[0]][R_CORE[1]] = [m0.x, m0.y, m1.x, m1.y, n_rect, gv.x, gv.y] + (
        [prof.buffer_address(), NW + 2] if prof is not None else []
    )
    redc_ct = [CB_X, CB_RINV, NW, nrounds_r, f32_bits(1.0 / 3840.0), f32_bits(1e-6)]

    DM = ttnn.DataMovementConfigDescriptor
    P0, P1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    N0, N1 = ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default
    FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
    if os.environ.get("GEMMA4_P4_FID"):  # timing probe only (e.g. LoFi: is the matmul math-bound?)
        fidelity = getattr(ttnn.MathFidelity, os.environ["GEMMA4_P4_FID"])
    cfg_c = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)

    mesh_prog = ttnn.MeshProgramDescriptor()
    n_dev = mesh.get_num_devices()
    shape = mesh.shape
    for col in range(shape[1]):
        coord = ttnn.MeshCoordinate(0, col)
        peer = ttnn.MeshCoordinate(0, 1 - col)
        fab_rt = ttnn.RuntimeArgs()
        peer_id = mesh.get_fabric_node_id(peer)
        fab_rt[F_CORE[0]][F_CORE[1]] = [
            int(peer_id.mesh_id),
            int(peer_id.chip_id),
            int(ttnn.get_global_semaphore_address(ready_sem)),
            m0.x,
            m0.y,
            m1.x,
            m1.y,
            n_rect,
        ]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_reader.cpp",
                source_type=FILE,
                core_ranges=wcrs,
                compile_time_args=[CB_W, bt, tb, page_bytes, pages, nbuf, CB_PROF, ring_blocks]
                + [pre_in[1] if pre_in is not None else 0, pre[3] if pre is not None else 0],
                runtime_args=rd_rt,
                defines=rdef,
                config=DM(processor=P1, noc=N0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_writer.cpp",
                source_type=FILE,
                core_ranges=wcrs,
                compile_time_args=wr_ct,
                runtime_args=wr_rt,
                defines=pdef,
                config=DM(processor=P0, noc=N1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_compute.cpp",
                source_type=FILE,
                core_ranges=wcrs,
                compile_time_args=cp_ct,
                runtime_args=cp_rt,
                defines=[d for d in pdef if d[0].startswith("P4_ABL")],
                config=cfg_c,
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_hub.cpp",
                source_type=FILE,
                core_ranges=fcrs,
                compile_time_args=hub_ct,
                runtime_args=hub_rt,
                defines=pdef,
                config=DM(processor=P0, noc=N1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_fabric.cpp",
                source_type=FILE,
                core_ranges=fcrs,
                compile_time_args=fab_ct,
                runtime_args=fab_rt,
                defines=pdef + ([("P4_2LINK", "1")] if P4_2LINK else []),
                config=DM(processor=P1, noc=N0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_gather.cpp",
                source_type=FILE,
                core_ranges=gcrs,
                compile_time_args=g_ct,
                runtime_args=g_rt,
                defines=pdef,
                config=DM(processor=P0, noc=N1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_gather.cpp",
                source_type=FILE,
                core_ranges=gcrs,
                compile_time_args=g1_ct,
                runtime_args=g_rt,
                defines=pdef,
                config=DM(processor=P1, noc=N0),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_red_dm.cpp",
                source_type=FILE,
                core_ranges=rcrs,
                compile_time_args=red_ct,
                runtime_args=red_rt,
                defines=pdef,
                config=DM(processor=P0, noc=N1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=f"{KDIR}/p4_red_compute.cpp",
                source_type=FILE,
                core_ranges=rcrs,
                compile_time_args=redc_ct,
                runtime_args=ttnn.RuntimeArgs(),
                config=cfg_c,
            ),
        ]
        if not GSPLIT:  # one gather kernel (BRISC, ROLE 2): drop the NCRISC half
            kernels = [
                k for k in kernels if not (k.kernel_source.endswith("p4_gather.cpp") and k.compile_time_args[10] == 1)
            ]
        if not full:  # no all-gathers: drop the gather hub (it would wait forever)
            kernels = [k for k in kernels if not k.kernel_source.endswith("p4_gather.cpp")]
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)
        fab_args = ttnn.setup_fabric_connection(
            mesh_device=mesh,
            src_fabric_node_id=mesh.get_fabric_node_id(coord),
            dst_fabric_node_id=peer_id,
            link_idx=0,
            program_descriptor=prog,
            worker_core=ttnn.CoreCoord(*F_CORE),
        )
        prog.kernels[4].runtime_args[F_CORE[0]][F_CORE[1]].extend(fab_args)
        if P4_2LINK:
            fab_args1 = ttnn.setup_fabric_connection(
                mesh_device=mesh,
                src_fabric_node_id=mesh.get_fabric_node_id(coord),
                dst_fabric_node_id=peer_id,
                link_idx=1,
                program_descriptor=prog,
                worker_core=ttnn.CoreCoord(*F_CORE),
            )
            prog.kernels[4].runtime_args[F_CORE[0]][F_CORE[1]].extend(fab_args1)
        mesh_prog[ttnn.MeshCoordinateRange(coord, coord)] = prog
    return mesh_prog


def reference(attn_per_chip, x, lw_per_chip, cfg, full=True):
    """fp32 torch reference of the same math. attn_per_chip: [B, nh*hd/2] per chip; x: [B, 3840]."""
    eps = cfg.eps

    def rms(t):
        return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)

    o = sum(a @ lw["wo"] for a, lw in zip(attn_per_chip, lw_per_chip))
    x1 = x + rms(o) * lw_per_chip[0]["post_attn_norm"]
    if not full:
        return x1
    hin = rms(x1)
    hs = [torch.nn.functional.gelu(hin @ lw["wg"], approximate="tanh") * (hin @ lw["wu"]) for lw in lw_per_chip]
    d = sum(h @ lw["wd"] for h, lw in zip(hs, lw_per_chip))
    return (x1 + rms(d) * lw_per_chip[0]["post_ff_norm"]) * lw_per_chip[0]["layer_scalar"]

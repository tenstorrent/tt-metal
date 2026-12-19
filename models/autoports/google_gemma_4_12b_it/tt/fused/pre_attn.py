"""Fused pre-attention decode program (P1): QKV projection + per-head q/k/v RMSNorm + rope, one program per chip.

Input: x [TH, 3840] bf16 ([TH, 32] tiles, the previous layer's residual copy; the input RMSNorm gamma is folded
into Wqkv and its 1/rms cancels in the per-head norms). Outputs (per user b < B, head-transposed): q [1, B, 8, hd],
k [1, B, nkv, hd], v [1, B, nkv, hd], bf16, height-sharded one user per core as the stock paged cache update and
SDPA decode ops expect.

Work split: the per-chip projection's output column tiles are grouped in rope pairs (tile j, j + hd/64 of one
head) = units; units are dealt to 24 workers (3 per DRAM bank, same cores as P4), each streaming its weight
columns from its own bank. Per-head sums of squares go to every worker sharing the head, which reduces its own
heads (fp32).
"""
import os
import struct

import torch

import ttnn

from .post_attn import F_CORE, NW, RECT, bank_stack, ring_geometry, upload_bank_stacked, weight_segments, workers
from .smm import crs

KDIR = "models/autoports/google_gemma_4_12b_it/tt/kernels"
KTX = 120
MAXU = 4
(CB_X, CB_W, CB_Y, CB_SQ, CB_ONES, CB_PSUM, CB_RINV, CB_GAM, CB_COS, CB_SIN, CB_Z, CB_OUT, CB_SLOT, CB_POS) = range(14)
CB_KB, CB_Q8 = 14, 15  # k/v outputs: bf16 scratch, and their packer-made bfp8 copies (kv8 path)
SEM_IN, SEM_RP, SEM_RINV = range(3)
KIND_Q, KIND_K, KIND_V, KIND_KV = range(4)


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def plan(glob, hd, nq=8, nkv=4):
    """Units (kind, head-in-tensor, pair, rinv index) dealt to workers bank by bank.
    sliding: rinv heads q0..7, k0..3, v0..3 (16); global: q0..7, kv (9)."""
    half = hd // 64
    heads = [(KIND_Q, h) for h in range(nq)]
    if glob:
        heads.append((KIND_KV, 0))
    else:
        heads += [(KIND_K, h) for h in range(nkv)] + [(KIND_V, h) for h in range(nkv)]
    units = [(kind, h, p, ri) for ri, (kind, h) in enumerate(heads) for p in range(half)]
    ws, banks = workers()
    per_bank = len(units) // 8
    assert per_bank * 8 == len(units)
    assign = [[] for _ in range(NW)]
    for b in range(8):
        bw = [i for i in range(NW) if banks[i] == b]
        bu = units[b * per_bank : (b + 1) * per_bank]
        sizes = [len(bu) // len(bw) + (1 if i < len(bu) % len(bw) else 0) for i in range(len(bw))]
        o = 0
        for i, n in zip(bw, sizes):
            assign[i] = bu[o : o + n]
            o += n
    assert max(len(a) for a in assign) <= MAXU
    # slots: one per (worker, touched head)
    slots, head_slots = [], {}
    for w in range(NW):
        touched = []
        for u in assign[w]:
            if u[3] not in touched:
                touched.append(u[3])
        assert len(touched) <= 2
        sl = []
        for ri in touched:
            head_slots.setdefault(ri, []).append(len(slots) + len(sl))
            sl.append(len(slots) + len(sl))
        slots.extend(sl)
        assign[w] = (assign[w], touched, sl)
    # each head's slots must be contiguous for the reducer
    order = []
    for ri in range(len(heads)):
        order += head_slots[ri]
    remap = {old: new for new, old in enumerate(order)}
    out = []
    for w in range(NW):
        us, touched, sl = assign[w]
        out.append((us, touched, [remap[s] for s in sl]))
    red = []
    o = 0
    for ri in range(len(heads)):
        red.append((o, len(head_slots[ri])))
        o += len(head_slots[ri])
    return out, red, len(heads), len(slots)


MAXP = 4  # most workers sharing one head


def peer_plan(plan_out):
    """Head-norm exchange without a reducer: every worker sends its partial sum of squares of each touched head to
    every worker touching that head (itself included) and reduces its own heads. Per worker: NSL local slots and,
    per touched head t, (first local slot, peers) with peers = [(worker, slot index at that worker)] in ascending
    worker order (the order R summed them in, so the sums are the same)."""
    nw = len(plan_out)
    touching = {}
    for w, (_, touched, _) in enumerate(plan_out):
        for ri in touched:
            touching.setdefault(ri, []).append(w)
    base, nsl = [], []
    for w, (_, touched, _) in enumerate(plan_out):
        b, o = [], 0
        for ri in touched:
            b.append(o)
            o += len(touching[ri])
        base.append(b)
        nsl.append(o)
    out = []
    for w, (_, touched, _) in enumerate(plan_out):
        heads = []
        for t, ri in enumerate(touched):
            ps = touching[ri]
            assert len(ps) <= MAXP
            # my partial goes to slot base[p][t_p] + index of me among the head's workers, at each peer p
            dst = [(p, base[p][plan_out[p][1].index(ri)] + ps.index(w)) for p in ps]
            heads.append((base[w][t], len(ps), dst))
        out.append((nsl[w], heads))
    return out


def column_index(kind, h, j, glob, hd, nq=8, nkv=4):
    tph = hd // 32
    if kind == KIND_Q:
        return h * tph + j
    if kind in (KIND_K, KIND_KV):
        return nq * tph + h * tph + j
    return (nq + nkv) * tph + h * tph + j


class PreAttnWeights:
    """Device weights of one layer's pre-attention part, both chips, plus its norm gammas."""

    def __init__(self, mesh, lw_per_chip, cfg, layer, wdtype=ttnn.bfloat8_b):
        self.glob = cfg.is_global(layer)
        self.hd = cfg.head_dim(layer)
        self.wdtype = wdtype
        self.plan, self.red, self.nh, self.nslot = plan(self.glob, self.hd)
        self.peers = peer_plan(self.plan)
        self.nsl = max(n for n, _ in self.peers)
        half = self.hd // 64
        _, banks = workers()
        stacks = []
        offs = tpb = None
        for lw in lw_per_chip:
            w = torch.cat([lw["wq"], lw["wk"]] + ([] if self.glob else [lw["wv"]]), dim=1)
            seqs = []
            for us, _, _ in self.plan:
                cols = []
                for kind, h, p, _ in us:
                    for j in (p, p + half):
                        c = column_index(kind, h, j, self.glob, self.hd)
                        cols.append(w[:, c * 32 : (c + 1) * 32])
                seqs.append(torch.cat(cols) if cols else torch.zeros(0, 32))
            st, offs, tpb = bank_stack(seqs, banks)
            stacks.append(st)
        self.offs, self.tpb = offs, tpb
        self.w = upload_bank_stacked(mesh, stacks, wdtype, tpb)
        self._mesh = mesh
        self._g = torch.cat([lw_per_chip[0]["q_norm"], lw_per_chip[0]["k_norm"]])
        self._gam = {}

    def stream(self, i, tb, bt=20):
        """Worker i's weight stream: (byte address inside its bank, blocks of bt tiles)."""
        ntiles = 2 * KTX * len(self.plan[i][0])
        assert ntiles % bt == 0
        return self.w.buffer_address() + self.offs[i] * tb, ntiles // bt

    def gam(self, th):
        """[th, 2*hd] rows replicated: q_norm | k_norm, [th, 32] tiles."""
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


def rope_table(mesh, cos, sin):
    """Per-position rows [cos(hd/2) | sin(hd/2)] fp32 (both halves of the HF tables are equal), ROW_MAJOR DRAM."""
    hd = cos.shape[1]
    t = torch.cat([cos[:, : hd // 2], sin[:, : hd // 2]], dim=1).contiguous()
    return ttnn.from_torch(
        t,
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


ROPE_CORES = [(x, y) for y in range(6, 9) for x in range(8)]  # disjoint from lm_head.EMBED_CORES (rows 0-5)


def kv8_tensors(mesh, nkv, hd, th):
    """The step's new K and V rows in the cache's format: bfp8_b [nkv * th, hd] DRAM tensors of [th, 32] tiles, tile
    (head h, column tile d) = page h * hd/32 + d, row b = user b. P1 packs them from its bf16 k / v outputs (the values
    paged_update_cache quantizes, through the same packer), P2 copies user b's row bytes into the cache tile."""
    z = torch.zeros(nkv * th, hd)
    return tuple(
        ttnn.from_torch(
            z,
            dtype=ttnn.bfloat8_b,
            layout=ttnn.TILE_LAYOUT,
            tile=ttnn.Tile([th, 32]),
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        for _ in range(2)
    )


def rope_tiles_tensor(mesh, hd, th):
    """Per-step rope tiles of one layer kind: hd/64 cos tiles then hd/64 sin tiles, each a [th, 32] fp32 tile in face
    layout (row b = user b) stored as one row of a ROW_MAJOR DRAM tensor (page = one tile)."""
    return ttnn.from_torch(
        torch.zeros(hd // 32, th * 32, dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def rope_prep_parts(mesh, ropes, pos, tiles, batch, th, cb0=1):
    """Kernel + circular buffers that fill tiles[kind] from the tables ropes[kind] at the users' positions, one tile
    per core on ROPE_CORES (sliding 8 + global 16): built into the step's embedding program so it costs no program
    of its own. Returns (kernels, cbs, io tensors)."""
    t32 = th * 128
    jobs = []
    for kind in ("sliding", "global"):
        rope, tl = ropes[kind], tiles[kind]
        hd = rope.shape[1]
        npair = hd // 64
        for which in (0, 1):  # cos, sin
            for j in range(npair):
                jobs.append((rope, tl, hd * 4, which * npair + j, which * hd * 2 + j * 128))
    cores = ROPE_CORES[: len(jobs)]
    assert len(cores) == len(jobs)
    cr = crs(cores)
    cbs = [
        ttnn.CBDescriptor(
            total_size=t32,
            core_ranges=cr,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb0, data_format=ttnn.float32, page_size=t32)],
        ),
        ttnn.CBDescriptor(
            total_size=64,
            core_ranges=cr,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=cb0 + 1, data_format=ttnn.uint32, page_size=64)],
        ),
    ]
    rt = ttnn.RuntimeArgs()
    for c, (rope, tl, row_bytes, page, off) in zip(cores, jobs):
        rt[c[0]][c[1]] = [rope.buffer_address(), pos.buffer_address(), tl.buffer_address(), row_bytes, page, off]
    ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()
    # both tables (and both tile tensors) are interleaved DRAM: their accessor args are the same
    ct = [cb0, cb0 + 1, batch, th] + ta(ropes["sliding"]) + ta(pos) + ta(tiles["sliding"])
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/rope_prep.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cr,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.RISCV_0_default
        ),
    )
    io = [ropes["sliding"], ropes["global"], pos, tiles["sliding"], tiles["global"]]
    return [k], cbs, io


def rope_prep(mesh, ropes, pos, tiles, batch, th):
    """Standalone rope prep (tests): fills tiles from ropes at pos."""
    ks, cbs, io = rope_prep_parts(mesh, ropes, pos, tiles, batch, th)
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=ks, cbs=cbs, semaphores=[]))


def user_cores(mesh, batch, start=0, skip_p4=True):
    """Cores of the height-sharded q/k/v: one user per core, row-major over the grid from core index `start`
    (each decode batch bucket owns its own range so their persistent L1 buffers stay small per core).
    The cores skip P1 / P4's 24 weight-streaming workers: the stock paged_update_cache programs (B > 4) run on these
    cores between P1 and P4, and P1 leaves P4's first weight blocks in L1 there (decode.PRE14_K)."""
    grid = mesh.compute_with_storage_grid_size()
    avoid = set(map(tuple, workers()[0])) if skip_p4 else set()  # stock SDPA decode (fallback) reads cores 0..B-1
    free = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in avoid]
    cores = free[start : start + batch]
    assert len(cores) == batch
    runs = []
    for c in cores:
        if runs and runs[-1][1] == c[1] and runs[-1][2] == c[0] - 1:
            runs[-1][2] = c[0]
        else:
            runs.append([c[0], c[1], c[0]])
    crs_ = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y), ttnn.CoreCoord(x1, y)) for x0, y, x1 in runs])
    return crs_, cores


def tensor_cores(t):
    """Row-major list of the cores of a sharded tensor's shard grid (shard i lives on core i)."""
    out = []
    for r in t.memory_config().shard_spec.grid.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                out.append((x, y))
    return sorted(out, key=lambda c: (c[1], c[0]))


def qkv_out_tensors(mesh, batch, nq, nkv, hd, start=0, skip_p4=True):
    shard_grid, _ = user_cores(mesh, batch, start, skip_p4)
    mem = ttnn.create_sharded_memory_config(
        (32, hd), shard_grid, ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
    )

    def mk(nh):  # no staging copy: the allocation pattern is the same for every batch size
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, batch, nh, hd]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, mem
        )

    return mk(nq), mk(nkv), mk(nkv)


def build_program(
    mesh,
    W: PreAttnWeights,
    x,
    rope,
    pos,
    q,
    k,
    v,
    batch,
    th,
    block_tiles=20,
    num_bufs=12,
    fidelity=ttnn.MathFidelity.HiFi2,
    kv8=None,
    pre_want=0,
    ring_blocks=None,
    pre=None,
):
    """kv8: (k8, v8) from kv8_tensors: also write the bfp8 new K/V rows for P2's fused cache update.
    pre_want: nonzero = take the ring blocks the previous program (this layer's predecessor's P4, build_program's
    pre) left in L1 under this tag (p4_reader.cpp PRE_IN); the ring is the program's first CB for that.
    pre: (W4, tag, k, p4_ring): once this program's own weight blocks are in, read the first k blocks of the same
    layer's P4 weight stream into the ring (P4's ring: same L1 address) and tag them at block p4_ring - 1
    (p4_reader.cpp PRE_OUT / PRE_EARLY; P4 takes them with PRE_IN)."""
    assert th in (1, 2, 4, 8, 16, 32) and 1 <= batch <= min(th, 16)
    ws, banks = workers()
    hd = W.hd
    t16, t32 = th * 64, th * 128
    gam = W.gam(th)
    tb, bt, nbuf, page_bytes, pages = ring_geometry(W.wdtype, block_tiles, num_bufs)
    ring_blocks = ring_blocks or nbuf  # ring size in blocks; nbuf - 1 reads in flight

    (rx0, ry0), (rx1, ry1) = RECT
    rect = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(rx0, ry0), ttnn.CoreCoord(rx1, ry1))})
    n_rect = (rx1 - rx0 + 1) * (ry1 - ry0 + 1)
    wcrs = crs(ws)
    fcrs = crs([F_CORE])
    v_ = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
    m0, m1 = v_((rx0, ry0)), v_((rx1, ry1))
    ucores = tensor_cores(q)
    assert len(ucores) == batch
    uv = [v_(c) for c in ucores]
    tdesc = ttnn.TileDescriptor(th, 32)

    def cbd(cb_id, dtype, page, n, cores, tiny=True):
        fmt = (
            ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page, tile=tdesc)
            if tiny
            else ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=dtype, page_size=page)
        )
        return ttnn.CBDescriptor(total_size=page * n, core_ranges=cores, format_descriptors=[fmt])

    bf, f32 = ttnn.bfloat16, ttnn.float32
    nt = 2 * MAXU
    cbs = [
        cbd(CB_W, W.wdtype, tb, bt * ring_blocks, wcrs, tiny=False),  # first: the L1 address P4 preloads
        cbd(CB_X, bf, t16, KTX, rect.merge(fcrs)),
        cbd(CB_Y, f32, t32, nt, wcrs),
        cbd(CB_SQ, f32, t32, nt, wcrs),
        cbd(CB_ONES, bf, 2048, 1, wcrs, tiny=False),
        cbd(CB_PSUM, f32, t32, 2, wcrs),
        cbd(CB_RINV, f32, t32, 2, wcrs),
        cbd(CB_GAM, bf, t16, nt, wcrs),
        cbd(CB_COS, f32, t32, MAXU, wcrs),
        cbd(CB_SIN, f32, t32, MAXU, wcrs),
        cbd(CB_Z, f32, t32, 2, wcrs),
        cbd(CB_OUT, bf, t16, 4, wcrs),
        cbd(CB_SLOT, f32, t32, W.nsl, wcrs),
        cbd(CB_POS, ttnn.uint32, 64, 1, wcrs, tiny=False),
    ]
    q8b = ttnn.Tile([th, 32]).get_tile_size(ttnn.bfloat8_b)
    if kv8 is not None:
        cbs += [cbd(CB_KB, bf, t16, 4, wcrs), cbd(CB_Q8, ttnn.bfloat8_b, q8b, 4, wcrs)]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=rect.merge(fcrs), initial_value=0) for i in range(3)]
    ta = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()

    rd_rt, wr_rt, cp_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ucoords = []
    for c in uv:
        ucoords += [c.x, c.y]
    for i, c in enumerate(ws):
        us, touched, sl = W.plan[i]
        ntiles = 2 * KTX * len(us)
        assert ntiles % bt == 0
        addr, nb = W.stream(i, tb, bt)
        rd = [banks[i], (banks[i] + i) & 3, 1, addr, nb, pre_want, 0]
        if pre is not None:
            W4, ptag, pk, _ = pre
            a4, nb4 = weight_segments(W4, i, tb, bt)[0]
            rd += [a4, min(pk, nb4), ptag]
        rd_rt[c[0]][c[1]] = rd
        nsl, heads = W.peers[i]
        wr = [len(us), gam.buffer_address(), rope.buffer_address(), pos.buffer_address()]
        wr += [q.buffer_address(), k.buffer_address(), v.buffer_address()]
        wr += [kv8[0].buffer_address(), kv8[1].buffer_address()] if kv8 is not None else [0, 0]
        wr += [len(touched), nsl]
        for t in range(2):
            dst = heads[t][2] if t < len(heads) else []
            wr.append(len(dst))
            for j in range(MAXP):
                if j < len(dst):
                    pc = v_(ws[dst[j][0]])
                    wr += [pc.x, pc.y, dst[j][1]]
                else:
                    wr += [0, 0, 0]
        for kind, h, p, _ in us:
            wr += [kind, h, p]
        wr_rt[c[0]][c[1]] = wr + ucoords
        cp = [len(us), len(touched)]
        for kind, h, p, ri in us:
            cp += [kind, ri, touched.index(ri)]
        cp.append(nsl)
        for t in range(2):
            cp += [heads[t][0], heads[t][1]] if t < len(heads) else [0, 0]
        cp_rt[c[0]][c[1]] = cp

    wr_ct = [CB_X, CB_ONES, CB_GAM, CB_COS, CB_SIN, CB_PSUM, CB_RINV, CB_OUT, CB_SLOT, CB_POS]
    wr_ct += [th, batch, W.nh, hd, SEM_IN, SEM_RP, SEM_RINV, KTX, CB_Q8, int(kv8 is not None), q8b]
    wr_ct += ta(gam) + ta(rope) + ta(pos) + (ta(kv8[0]) + ta(kv8[1]) if kv8 is not None else ta(gam) + ta(gam))
    cp_ct = [CB_X, CB_W, CB_Y, CB_SQ, CB_ONES, CB_PSUM, CB_RINV, CB_GAM, CB_COS, CB_SIN, CB_Z, CB_OUT, bt, W.nh, KTX]
    cp_ct += [CB_SLOT, f32_bits(1.0 / hd), f32_bits(1e-6), CB_KB, CB_Q8, int(kv8 is not None)]
    hub_ct = [CB_X, KTX, SEM_IN, th] + ta(x)
    hub_rt = ttnn.RuntimeArgs()
    hub_rt[F_CORE[0]][F_CORE[1]] = [x.buffer_address(), m0.x, m0.y, m1.x, m1.y, n_rect]

    DM = ttnn.DataMovementConfigDescriptor
    P0, P1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
    N0, N1 = ttnn.NOC.RISCV_0_default, ttnn.NOC.RISCV_1_default
    FILE = ttnn.KernelDescriptor.SourceType.FILE_PATH
    cfg_c = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/p4_reader.cpp",
            source_type=FILE,
            core_ranges=wcrs,
            compile_time_args=[CB_W, bt, tb, page_bytes, pages, nbuf, CB_POS, ring_blocks, ring_blocks - 1]
            + [pre[3] if pre is not None else 0],
            runtime_args=rd_rt,
            defines=[("PRE_IN", "1")] + ([("PRE_OUT", "1"), ("PRE_EARLY", "1")] if pre is not None else [])
            # timing ablation only (wrong results): P1 computes on whatever its ring holds, no weight reads
            + ([("P4_ABL_NOREAD", "1")] if "p1noread" in os.environ.get("DM_ABLATE", "") else []),
            config=DM(processor=P1, noc=N0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/p1_writer.cpp",
            source_type=FILE,
            core_ranges=wcrs,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            config=DM(processor=P0, noc=N1),
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/p1_compute.cpp",
            source_type=FILE,
            core_ranges=wcrs,
            compile_time_args=cp_ct,
            runtime_args=cp_rt,
            config=cfg_c,
        ),
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/p1_hub.cpp",
            source_type=FILE,
            core_ranges=fcrs,
            compile_time_args=hub_ct,
            runtime_args=hub_rt,
            defines=[("P1_XSKIP", "1")] if "xmc" in os.environ.get("DM_ABLATE", "") else [],
            config=DM(processor=P0, noc=N1),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)


def reference(x, lw, cfg, layer, pos, eps=1e-6):
    """fp32 reference of one chip's q, k, v [B, nh, hd] for hidden rows x [B, 3840] at positions pos [B]
    (includes the input norm's 1/rms that the device drops; gammas are folded in lw)."""
    from ..weights import rope_tables

    glob = cfg.is_global(layer)
    hd = cfg.head_dim(layer)
    r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    xn = x * r
    B = x.shape[0]

    def rms(t, w=None):
        y = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
        return y if w is None else y * w

    cos, sin = rope_tables(cfg, "global" if glob else "sliding", int(pos.max()) + 1)
    c, s = cos[pos][:, None], sin[pos][:, None]

    def rope(t):
        h = t.shape[-1] // 2
        return t * c + torch.cat([-t[..., h:], t[..., :h]], -1) * s

    q = rope(rms((xn @ lw["wq"]).view(B, -1, hd), lw["q_norm"]))
    kp = (xn @ lw["wk"]).view(B, -1, hd)
    vp = kp if glob else (xn @ lw["wv"]).view(B, -1, hd)
    k = rope(rms(kp, lw["k_norm"]))
    v = rms(vp)
    return q, k, v

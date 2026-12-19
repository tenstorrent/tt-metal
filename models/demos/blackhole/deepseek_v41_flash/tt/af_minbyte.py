# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_AF_MINBYTE=1 (weight upload + call time, default off; meant to be bit-exact, checked on device per T): the attention front
without the replicated wqkv stream.

Today every chip streams all of wqkv (9.75 MB bfp8: bank core b computes y tiles [7b, 7b + 7) from its bank's 1.22 MB). Here chip
column c computes only the 7 tiles bank core c computes today, one tile per bank core (160 K tiles each, 174 KB), and the row exchanges
them:
  stage A  attn_front(mb="A"): bank core t of chip column c computes y tile 7c + t (same K blocking / tile products as today) and
           writes it to the staging rows t * MT + m (tiny 8x32 tiles, 512 B);
  push     tt/idx_push.Push: the 7 * MT staging rows of every chip land in slot c of the landing tensor of all 8 chips of its mesh row
           (one flag increment per page);
  stage B  attn_front(mb=push): bank core b waits for flag b, takes y tiles [7b, 7b + 7) from landing slot b and runs the rest of the
           front (q / kv norm, wq_b) with no wqkv stream.
Landing hazard: two Push instances rotate; a chip can reuse an instance only after every peer has pushed the next call, which they
do after reading this one.
"""
import os

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import DIM, HEAD_DIM, Q_LORA, _wtype, attn_front
from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import Push

NKT = (Q_LORA + HEAD_DIM) // 32  # 56 wqkv column tiles
PER = 7  # tiles per bank core today = per chip column here


def enabled():
    return os.environ.get("DSV41_AF_MINBYTE", "0") == "1"


def build():
    """upload the stage-A weight copy: DSV41_AF_MINBYTE, or DSV41_AF_MINBYTE_BUILD alone (round A/B: the path is then a call-time switch)"""
    return enabled() or os.environ.get("DSV41_AF_MINBYTE_BUILD", "0") == "1"


def mb_weight(md, w):
    """w [1, 1, DIM, 1792] ([in, out], torch) -> the stage-A copy: on chip column c, bank t (< 7) holds column tile 7c + t (160 K tiles in
    K order), bank 7 zeros. Format as the streamed copies (AF_WDT)."""
    rows, cols = tuple(md.shape)
    # (cols == 1: chip column 0's copy only; single-chip compile / sim checks)
    assert cols in (1, 8) and int(w.shape[-1]) == NKT * 32 and int(w.shape[-2]) == DIM, (
        tuple(md.shape),
        tuple(w.shape),
    )
    w = w.reshape(DIM, NKT * 32).float()
    blocks = []
    for c in range(cols):
        for t in range(8):
            g = PER * c + t
            blocks.append(w[:, g * 32 : (g + 1) * 32] if t < PER else torch.zeros(DIM, 32))
    full = torch.cat(blocks, dim=1).reshape(1, 1, DIM, cols * 8 * 32)
    dram_crs = ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(md.dram_grid_size().x - 1, md.dram_grid_size().y - 1))}
    )
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_crs, [DIM, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        full.contiguous(),
        dtype=_wtype(),
        layout=ttnn.TILE_LAYOUT,
        device=md,
        memory_config=mem,
        mesh_mapper=ttnn.ShardTensor2dMesh(md, dims=(None, 3), mesh_shape=(rows, cols)),
    )


_POOL = {}


def _pool(md, MT):
    key = (id(md), MT)
    ent = _POOL.get(key)
    if ent is None:
        n = int(os.environ.get("DSV41_AF_MINBYTE_PUSH_N", "2"))
        assert n >= 2, "one landing instance is not safe (see module doc)"
        staging = ttnn.from_torch(
            torch.zeros(1, 1, PER * MT, 256, dtype=torch.bfloat16),
            device=md,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        ent = {"st": staging, "p": [Push(md, PER * MT, 512, PER, links=2) for _ in range(n)], "i": 0}
        _POOL[key] = ent
    return ent


def af_minbyte(x, w1mb, w2, gamma, qr, kvn, q, T=None, slot=None, **kw):
    """same outputs as attn_front(x, w1, w2, gamma, qr, kvn, q, stage=3, **kw) with w1mb = mb_weight(w1). ``slot`` (e.g. the layer
    index) picks the landing instance; None rotates. Back-to-back calls with no row collective in between must alternate instances.
    """
    md = x.device()
    T = int(x.shape[-2]) if T is None else T
    MT = 1 if T <= 8 else 2
    ent = _pool(md, MT)
    if slot is None:
        slot = ent["i"]
        ent["i"] += 1
    push = ent["p"][slot % len(ent["p"])]
    kw = dict(kw)
    kw.pop("stage", None)
    ka = dict(kw)
    if os.environ.get("DSV41_AF_MINBYTE_XMCAST", "0") == "1":
        # stage A: x reaches every core by one multicast per column strip (same bytes; the x exchange is on stage A's critical
        # path, which the 4 us weight stream no longer hides)
        ka["x_mcast"] = 1
    attn_front(x, w1mb, w2, gamma, ent["st"], kvn, q, stage=1, T=T, mb="A", **ka)
    push(ent["st"])
    attn_front(x, w1mb, w2, gamma, qr, kvn, q, stage=3, T=T, mb=push, **kw)
    return qr, kvn, q


# ---------------------------------------------------------------------------------------------------------------------------------
# DSV41_AF_MINBYTE_FUSED=1 (call time, with DSV41_AF_MINBYTE): stage A, the push and stage B as ONE program per chip on disjoint cores, so
# stage B's wq_b stream (the bank cores) starts at launch and runs while stage A and the push run:
#   stage A on 8 helper cores (one per DRAM bank, in a column next to the bank cores' column; they read the same bank shard over the NOC),
#           each increments semaphore SIG_SEM of the 4 push cores once its staging rows are written;
#   push    the Push comm kernels (QP_WAIT_N = 8: they open their fabric connection, then wait for the 8 stage-A cores);
#   stage B on the bank cores, unchanged (waits for its landing flags).
# Same stage-A and stage-B kernels, same tile products and order: the outputs are those of the 3-program form.
SIG_SEM = 0


def fused_enabled(T=None):
    """DSV41_AF_MINBYTE_FUSED=1, for fronts of at most DSV41_AF_MINBYTE_FUSED_MAXT token rows (default 16 = every front; the 40-layer
    round A/B at B=8 measured the fused form ahead at T <= 8 and behind the 3-program form at T 12)."""
    return os.environ.get("DSV41_AF_MINBYTE_FUSED", "0") == "1" and (
        T is None or T <= int(os.environ.get("DSV41_AF_MINBYTE_FUSED_MAXT", "16"))
    )


def _chip_cores(md):
    """{(row, col): [bank cores by bank]} (DSV41_DENSE_PLACE classes, else the first chip's assignment everywhere)."""
    from models.demos.blackhole.deepseek_v41_flash.tt import bank_place as BP

    rows, cols = tuple(md.shape)
    if not BP.enabled():
        fc = [(c.x, c.y) for c in BP.front_cores(md)]
        return {(r, c): fc for r in range(rows) for c in range(cols)}
    out = {}
    for cores, chips in BP.classes(md):
        for rc in chips:
            out[rc] = list(cores)
    return out


def _helpers(md, bank):
    """one helper core per bank core: same row, in the nearest column that holds no bank core (all helpers of one bank column go to one
    column, so the rect spans of stage A and stage B stay disjoint)."""
    grid = md.compute_with_storage_grid_size()
    bcols = {x for x, _ in bank}
    hcol = {}
    for x in sorted(bcols):
        for dx in (1, -1, 2, -2, 3, -3):
            h = x + dx
            if 0 <= h < grid.x and h not in bcols and h not in hcol.values():
                hcol[x] = h
                break
        assert x in hcol, (x, bcols)
    return [(hcol[x], y) for x, y in bank]


class PushF(Push):
    """Push whose comm kernels run inside another program (DSV41_AF_MINBYTE_FUSED): comm cores given, each waits for ``wait_n``
    increments of its semaphore SIG_SEM before it reads the source rows."""

    def __init__(self, md, nr, pb, rp, comm_xs, links=2):
        super().__init__(md, nr, pb, rp, links=links)
        grid = md.compute_with_storage_grid_size()
        assert len(comm_xs) >= 2 * self.lanes
        self.comm = {(d, l): (comm_xs[self.lanes * d + l], grid.y - 1) for d in (0, 1) for l in range(self.lanes)}

    def sig_phys(self):
        return [self._phys(*xy) for xy in self.comm.values()]

    def part(self, coord, q_rm, wait_n):
        """-> (ProgramDescriptor of this chip's comm kernels without fabric args, [(kernel index, dst node, link, CoreCoord)])"""
        from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import KDIR as PKDIR
        from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import NC as PNC
        from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import RING as PRING
        from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import _acc as pacc
        from models.demos.blackhole.deepseek_v41_flash.tt.idx_push import _cores as pcores

        md = self.md
        PKT = self.rp * self.pb
        NP = self.np
        gper = max(len(range(ln, NP, self.lanes)) for ln in range(self.lanes))
        fx, fy = self._phys(*self.fcore)
        r, col = coord
        src = md.get_fabric_node_id(ttnn.MeshCoordinate(r, col))
        fwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col + 1) % PRING))
        bwd_n = md.get_fabric_node_id(ttnn.MeshCoordinate(r, (col - 1) % PRING))
        comm_set = pcores(list(self.comm.values()))
        cbs = [
            ttnn.CBDescriptor(
                total_size=PKT * gper,
                core_ranges=comm_set,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=PKT)],
            )
        ]
        kernels, fab = [], []
        for name, ndist, dr in (("fwd", 4, 0), ("bwd", 3, 1)):
            for lk in range(self.lanes):
                cx, cy = self.comm[(dr, lk)]
                rt = ttnn.RuntimeArgs()
                rt[cx][cy] = [col, fx, fy] + list(self.flag_addrs)
                k = ttnn.KernelDescriptor(
                    kernel_source=f"{PKDIR}/qp_comm.cpp",
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=pcores([(cx, cy)]),
                    compile_time_args=[dr, ndist, self.nr, lk, self.lanes, 0, 3 + PNC, self.nh, self.rp, self.pb]
                    + pacc(q_rm)
                    + pacc(self.land),
                    runtime_args=rt,
                    common_runtime_args=[q_rm.buffer_address(), self.land.buffer_address()],
                    config=ttnn.WriterConfigDescriptor(),
                )
                k.defines = [("QP_WAIT_N", str(wait_n)), ("QP_WAIT_SEM", str(SIG_SEM))]
                kernels.append(k)
                fab.append(
                    (len(kernels) - 1, fwd_n if name == "fwd" else bwd_n, lk % self.links, ttnn.CoreCoord(cx, cy))
                )
        prog = ttnn.ProgramDescriptor(
            kernels=kernels,
            semaphores=[ttnn.SemaphoreDescriptor(id=SIG_SEM, core_ranges=comm_set, initial_value=0)],
            cbs=cbs,
        )
        return prog, fab


def _comm_xs(md, chip_cores):
    """columns for the push cores (bottom row): no bank or helper column of any chip"""
    grid = md.compute_with_storage_grid_size()
    used = set()
    for bank in chip_cores.values():
        used |= {x for x, _ in bank} | {x for x, _ in _helpers(md, bank)}
    xs = [x for x in range(grid.x - 1, -1, -1) if x not in used]
    assert len(xs) >= 4, (used, grid.x)
    return sorted(xs[:4])


def _fpool(md, MT):
    key = (id(md), MT, "F")
    ent = _POOL.get(key)
    if ent is None:
        n = int(os.environ.get("DSV41_AF_MINBYTE_PUSH_N", "2"))
        assert n >= 2, "one landing instance is not safe (see module doc)"
        cc = _chip_cores(md)
        xs = _comm_xs(md, cc)
        ent = {
            "st": _pool(md, MT)["st"],
            "p": [PushF(md, PER * MT, 512, PER, xs, links=2) for _ in range(n)],
            "i": 0,
            "cores": cc,
        }
        _POOL[key] = ent
    return ent


def af_minbyte_fused(x, w1mb, w2, gamma, qr, kvn, q, T=None, slot=None, **kw):
    """af_minbyte as one program per chip (see above); same outputs."""
    from models.demos.blackhole.deepseek_v41_flash.tt import comb_defer as CD
    from models.demos.blackhole.deepseek_v41_flash.tt.attn_front import _program
    from models.demos.blackhole.deepseek_v41_flash.tt.fabric_compat import routing_plane_connection
    from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _hash

    md = x.device()
    T = int(x.shape[-2]) if T is None else T
    MT = 1 if T <= 8 else 2
    ent = _fpool(md, MT)
    if slot is None:
        slot = ent["i"]
        ent["i"] += 1
    push = ent["p"][slot % len(ent["p"])]
    st = ent["st"]
    kw = dict(kw)
    kw.pop("stage", None)
    a = dict(eps=1e-20, ring_tiles=240, use_ds_init=1, fp32=0, x_split=0, x_mcast=0, split=1)
    a.update(kw)
    xa = 1 if os.environ.get("DSV41_AF_MINBYTE_XMCAST", "0") == "1" else a["x_mcast"]
    common = (a["eps"], a["ring_tiles"], a["use_ds_init"], a["fp32"], a["x_split"])
    sig = (SIG_SEM, push.sig_phys())
    io = [x, w1mb, w2, gamma, st, qr, kvn, q, push.land]
    job = CD._PENDING.pop(id(md), None)
    if job is not None:
        io = io[:-1] + [job.skin, job.comb] + io[-1:]
    rows, cols = tuple(md.shape)
    mpd = ttnn.MeshProgramDescriptor()
    built = {}
    progs = {}
    for r in range(rows):
        for c in range(cols):
            bank = ent["cores"][(r, c)]
            key = tuple(bank)
            if key not in built:
                cb = [ttnn.CoreCoord(*xy) for xy in bank]
                ch = [ttnn.CoreCoord(*xy) for xy in _helpers(md, bank)]
                pa = _program(ch, x, w1mb, w2, gamma, st, kvn, q, 1, *common, xa, a["split"], None, T, "A", sig)
                pb = _program(cb, x, w1mb, w2, gamma, qr, kvn, q, 3, *common, a["x_mcast"], a["split"], None, T, push)
                built[key] = (pa, pb)
            pa, pb = built[key]
            pp, fab = push.part((r, c), st, 8)
            prog = ttnn.merge_program_descriptors([pa, pb, pp])
            off = len(pa.kernels) + len(pb.kernels)
            src = md.get_fabric_node_id(ttnn.MeshCoordinate(r, c))
            for ki, dst, link, core in fab:
                fargs = routing_plane_connection(md, src, [dst], [link], prog, off + ki, core)
                prog.kernels[off + ki].runtime_args[core.x][core.y].extend(fargs)
            prog.custom_program_hash = _hash(
                0xAFF, pa.custom_program_hash, pb.custom_program_hash, c, push.flag_addrs[0], push.land.buffer_address()
            )
            if job is not None:
                prog = CD.attach(md, prog, job)
            progs[(r, c)] = prog
    from models.demos.blackhole.deepseek_v41_flash.tt import ovl_pf

    # DSV41_OVL_PFHOST: the call_post's weight prefetch on this program's idle cores (tt/ovl_pf.py)
    if ovl_pf.enabled():
        progs, extra = ovl_pf.host(md, progs)
        io = io[:-1] + extra + io[-1:]
    for (r, c), prog in progs.items():
        coord = ttnn.MeshCoordinate(r, c)
        mpd[ttnn.MeshCoordinateRange(coord, coord)] = prog
    ttnn.generic_op(io, mpd)
    return qr, kvn, q

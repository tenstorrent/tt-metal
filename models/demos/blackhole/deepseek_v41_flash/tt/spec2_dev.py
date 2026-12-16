# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Device side of spec2 Stage B (DSV41_SPEC2_SAMPLED): persistent buffers, the candidate top-32 and the two programs
(draft_kernels/s2_verify.cpp, draft_kernels/s2_draw.cpp). The arithmetic of both programs is tt/spec2_stageb.py."""

import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import KDIR, _crs, _kernel
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash
from models.demos.blackhole.deepseek_v41_flash.tt.spec2_stageb import DBG_W, KC, NCOL, PAR_W, ST_W

BLOCK = 5  # draft steps per round


def _up64(b):
    return -(-int(b) // 64) * 64


def _ib(t):
    if t.dtype == ttnn.uint16:
        return 2
    if t.dtype in (ttnn.uint32, ttnn.int32):
        return 4
    raise ValueError(f"candidate ids of dtype {t.dtype}")


class Spec2Buffers:
    """Persistent per-mesh-row buffers shared by every runner of one drafter (all k, all decode buckets): the round parameters
    (uint32 [U, 64] per device), the drafter law store (uint32 [5U, 80], row 5u + step) and the verify debug rows (uint32 [U, 16]).
    Allocated before any trace capture; ``qok`` [rows * U] (host) marks the model users whose store rows hold the drafts of their
    last round."""

    def __init__(self, md, U):
        rows, cols = tuple(md.shape)
        self.md, self.U, self.rows = md, int(U), rows
        self.map = ttnn.ShardTensor2dMesh(md, dims=(0, None), mesh_shape=(rows, cols))
        mk = lambda r, w: ttnn.from_torch(  # noqa: E731
            torch.zeros(rows * r, w, dtype=torch.int32),
            device=md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=self.map,
        )
        self.par = mk(self.U, PAR_W)
        self.store = mk(BLOCK * self.U, ST_W)
        self.dbg = mk(self.U, DBG_W)
        self.qok = torch.zeros(rows * self.U, dtype=torch.bool)

    def upload(self, host):
        """host: [rows * U, PAR_W] integer rows (values < 2^31), model-user order."""
        h = torch.as_tensor(host).to(torch.int32).reshape(self.rows * self.U, PAR_W).contiguous()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(h, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.map), self.par
        )

    def read_dbg(self):
        """-> [rows * U, 16] long (row leader devices)."""
        cols = self.md.shape[1]
        devs = ttnn.get_device_tensors(self.dbg)
        return torch.cat([ttnn.to_torch(devs[r * cols]).reshape(self.U, DBG_W) for r in range(self.rows)]).long()


def local_cands(x):
    """[1,1,R,V/cols] fp32 (tile or row-major) -> (values bf16, column-local ids) [1,1,R,32] TILE, sorted descending."""
    t = x if x.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(x, ttnn.TILE_LAYOUT)
    return ttnn.topk(ttnn.typecast(t, ttnn.bfloat16), k=KC, dim=-1, largest=True, sorted=True)


def gather_cands(mc, ccl, v, i, **kw):
    """All-gather of the column candidates over the mesh row -> [1,1,R,256] each (column c = tile c)."""
    return mc.allgather(v, ccl, axis=1, dim=3, **kw), mc.allgather(i, ccl, axis=1, dim=3, **kw)


def _cores(mesh, n):
    grid = mesh.compute_with_storage_grid_size()
    allc = [(cx, cy) for cy in range(grid.y) for cx in range(grid.x)]
    assert n <= len(allc)
    return allc[:n]


def verify(cv, ci, base, ctrl, bufs, a_in, U, nmax):
    """s2_verify.cpp: writes the T rows' tokens into ``a_in`` (uint32 RM [T,1]) for U users of at most ``nmax`` rows each (row spans in the
    parameter rows). cv / ci: gathered candidates [1,1,T,256]; base: exact greedy tokens uint32 RM [T,1]; ctrl: int32 RM [>= T, >= 2].
    """
    assert int(cv.shape[-1]) == NCOL * KC and int(ci.shape[-1]) == NCOL * KC and 2 <= nmax <= 6 and U >= 1
    mesh = cv.device()
    ib = _ib(ci)
    bslot, cslot = _up64(base.buffer_aligned_page_size()), _up64(ctrl.buffer_aligned_page_size())
    pslot, sslot = _up64(bufs.par.buffer_aligned_page_size()), _up64(bufs.store.buffer_aligned_page_size())
    dslot = _up64(bufs.dbg.buffer_aligned_page_size())
    cores = _cores(mesh, U)
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    for u, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [u]
    io = [cv, ci, base, ctrl, bufs.par, bufs.store, a_in, bufs.dbg]
    ct = [0, nmax, ib, bslot, cslot, pslot, sslot, dslot]
    for t in io:
        ct += _acc(t)
    law_bytes = 4 + 8 * KC
    scratch = (
        NCOL * 2048
        + NCOL * 1024 * ib
        + nmax * (bslot + cslot + 64 + law_bytes)
        + pslot
        + 5 * sslot
        + dslot
        + 4 * KC
        + 256
    )
    kern = _kernel(
        f"{KDIR}/s2_verify.cpp", core_set, ct, rt, ttnn.ReaderConfigDescriptor(), [t.buffer_address() for t in io]
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, 0, 1, _up64(scratch), ttnn.uint32)])
    prog.custom_program_hash = _hash(0xD20, U, tuple(ct))
    ttnn.generic_op(io, prog)
    return a_in


def draw(gsrc, cv, ci, bufs, embed, step, tile_out=False):
    """s2_draw.cpp for draft step ``step``: (tok uint32 RM [U,1], emb bf16 RM [1,1,U,E][, emb_t TILE]) as pair_select returns them; the token
    is the stock tail's draft (``gsrc`` uint32 RM [5U,1], row step U + u) for draft-mode-0 users and a draw from q for the others (their law
    rows written to the store)."""
    U = int(cv.shape[2])
    E = int(embed.shape[-1])
    assert U <= 32 and 0 <= step < BLOCK and int(cv.shape[-1]) == NCOL * KC
    assert gsrc.layout == ttnn.ROW_MAJOR_LAYOUT and gsrc.dtype == ttnn.uint32 and int(gsrc.buffer_page_size()) == 4
    assert embed.layout == ttnn.ROW_MAJOR_LAYOUT and embed.dtype == ttnn.bfloat16
    assert not tile_out or E % 32 == 0
    mesh = cv.device()
    dram = ttnn.DRAM_MEMORY_CONFIG
    tok = ttnn.allocate_tensor_on_device(ttnn.Shape([U, 1]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    emb = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, U, E]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, dram)
    emb_t = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, U, E]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram)
        if tile_out
        else None
    )
    ib = _ib(ci)
    pslot, sslot = int(bufs.par.buffer_aligned_page_size()), int(bufs.store.buffer_aligned_page_size())
    gslot = int(gsrc.buffer_aligned_page_size())
    assert pslot % 64 == 0 and sslot % 64 == 0
    cores = _cores(mesh, U)
    core_set = _crs(cores)
    rt = ttnn.RuntimeArgs()
    for u, (cx, cy) in enumerate(cores):
        rt[cx][cy] = [u]
    emb_page = E * 2
    ct = [0, emb_page, int(step), ib, pslot, sslot, int(tile_out), U, gslot]
    for t in (gsrc, tok, embed, emb, cv, ci, bufs.par, bufs.store, emb_t if tile_out else emb):
        ct += _acc(t)
    scratch = (
        _up64(gslot) + 64 + 2 * _up64(emb_page) + 512 + pslot + sslot + NCOL * 2048 + NCOL * 1024 * ib + 4 + 8 * KC
    )
    common = [t.buffer_address() for t in (gsrc, tok, embed, emb, cv, ci, bufs.par, bufs.store)]
    if tile_out:
        common.append(emb_t.buffer_address())
    kern = _kernel(f"{KDIR}/s2_draw.cpp", core_set, ct, rt, ttnn.ReaderConfigDescriptor(), common)
    prog = ttnn.ProgramDescriptor(
        kernels=[kern], semaphores=[], cbs=[_cb(core_set, 0, 1, _up64(scratch), ttnn.float32)]
    )
    prog.custom_program_hash = _hash(0xD22, tuple(ct))
    ttnn.generic_op([gsrc, embed, cv, ci, bufs.par, tok, emb, bufs.store] + ([emb_t] if tile_out else []), prog)
    return (tok, emb, emb_t) if tile_out else (tok, emb)


def blend(a, b, bufs, U):
    """s2_blend.cpp: quantized confidences uint32 [1, 5U]: b where the user's draft mode is 1, else a (the stock tail's)."""
    from models.demos.blackhole.deepseek_v41_flash.tt.draft_fused import _rm_pages

    mesh = a.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 5 * U]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    (pa, ea), (pb, eb) = _rm_pages(a), _rm_pages(b)
    slot = _up64(max(int(a.buffer_aligned_page_size()), int(b.buffer_aligned_page_size())))
    pslot = int(bufs.par.buffer_aligned_page_size())
    core_set = _crs([(0, 0)])
    io = [a, b, bufs.par, out]
    ct = [0, U, ea, eb, slot, pslot]
    for t in io:
        ct += _acc(t)
    n = 5 * U
    scratch = (-(-n // ea) + -(-n // eb)) * slot + U * pslot + _up64(4 * n)
    kern = _kernel(
        f"{KDIR}/s2_blend.cpp",
        core_set,
        ct,
        ttnn.RuntimeArgs(),
        ttnn.ReaderConfigDescriptor(),
        [t.buffer_address() for t in io],
    )
    prog = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=[_cb(core_set, 0, 1, _up64(scratch), ttnn.uint32)])
    prog.custom_program_hash = _hash(0xD23, tuple(ct))
    ttnn.generic_op(io, prog)
    return out

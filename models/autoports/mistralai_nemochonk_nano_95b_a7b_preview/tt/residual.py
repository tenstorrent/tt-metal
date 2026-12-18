"""Fused wide-residual kernels for prefill (RESIDUAL.md; kernels in residual_kernels/, layout in resid_common.h).

One program per residual op, on every chip of the mesh (the streams are replicated; same program, same addresses):
  read        h_q = RMSNorm_{gamma_q}(sum_s c_qs X_s)                      q < nreads (1 or 2)
  write_read  X_s <- ret_s X_s + wr_s u (in place), then the reads of the next sublayer on the updated X, in one pass
  write       the write alone (the last sublayer)
X_s: fp32 [1, 1, T, 3072] TILE, DRAM interleaved; u: bf16 or fp32, same layout; h_q: bf16 (round to nearest even).

`Streams` keeps the API of glue.Streams (read, write) and adds `reads` / `write_read`. NEMO_RESID=ttnn switches it
to the ttnn-op path (glue.TtnnStreams math) for A/B checks.
"""
from __future__ import annotations

import os
import struct
from pathlib import Path

import torch

import ttnn

from . import ckpt
from .fused.program import crs

KDIR = Path(__file__).resolve().parent / "residual_kernels"
D = ckpt.D
WT = D // 32
FP, BF = ttnn.float32, ttnn.bfloat16
TB = {FP: 4096, BF: 2048}
# L1 contract (doc/DESIGN.md): prefill programs keep their static CBs below L1_top - 320 KB on every core (the decode
# step's resident buffers live above, same process in serving). Blackhole Tensix L1 = 1536 KB (blackhole_140_arch.yaml
# worker_l1_size); static CBs are placed from the allocator's L1 base upwards.
L1_TOP = 1536 * 1024
DECODE_RESERVED = 320 * 1024
CB_X, CB_U, CB_XO, CB_A, CB_SQ, CB_TMP, CB_PART, CB_LAND, CB_RS, CB_G, CB_H = range(11)


def f32bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


class Norm:
    """An RMSNorm weight in both layouts: `rm` ROW_MAJOR [1,1,D/32,32] bf16 (ttnn.rms_norm) and `tiles` fp32
    [1,1,32,D] TILE with 32 equal rows (the fused kernels)."""

    def __init__(self, mesh, name: str):
        w = ckpt.vec(name)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.rm = ttnn.from_torch(w.reshape(1, 1, -1, 32), dtype=BF, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                  memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=rep)
        self.tiles = ttnn.from_torch(w.reshape(1, 1, 1, D).expand(1, 1, 32, D).contiguous(), dtype=FP,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                     mesh_mapper=rep)


def placement(mesh, per_bank: int):
    """slots[k][m]: the core of DRAM bank k in group m; per group one core per bank, each the free core nearest
    (Manhattan, logical) to its bank's optimal reader core."""
    grid = mesh.compute_with_storage_grid_size()
    opt = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    if per_bank * len(opt) > len(free):
        raise ValueError(f"{per_bank} cores per bank x {len(opt)} banks > {len(free)} cores")
    slots = [[None] * per_bank for _ in opt]
    for m in range(per_bank):
        for k, o in enumerate(opt):
            best = min(free, key=lambda p: (abs(p[0] - o.x) + abs(p[1] - o.y), abs(p[1] - o.y), p))
            free.remove(best)
            slots[k][m] = ttnn.CoreCoord(*best)
    return slots


class ResidualKernels:
    """Builds and launches the fused residual programs. per_bank: cores per DRAM bank (= number of groups);
    chunk: column tiles per CB push; nbuf: chunks of buffering in the X / u / X' / h CBs; read_noc: NoC of the
    readers (NCRISC; the writers take the other): "0", "1", "mix" (odd groups read on NOC1, write on NOC0) or
    "auto" (default): "mix" for programs that write X back, "0" for reads only (tests/test_residual.py --tune:
    the X' writes are the slow part, and spreading them over both NoCs helped writes but slowed pure reads)."""

    def __init__(self, mesh, per_bank: int | None = None, chunk: int = 4, nbuf: int = 3, read_noc: str | None = None,
                 abl: int = 0, wlag: int | None = None):
        self.mesh = mesh
        self.G = mesh.dram_grid_size().x
        nopt = len(mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
        assert nopt == self.G and WT % self.G == 0, (nopt, self.G)
        self.ncol = WT // self.G
        grid = mesh.compute_with_storage_grid_size()
        if per_bank is None:
            per_bank = int(os.environ.get("NEMO_RESID_PER_BANK", "0")) or (grid.x * grid.y) // self.G
        self.NG = per_bank
        self.B = chunk
        self.nbuf = nbuf
        self.read_noc = read_noc or os.environ.get("NEMO_RESID_NOC", "auto")
        self.abl = abl  # ablation bits (timing only; residual_kernels/resid_common.h)
        self.wlag = int(os.environ.get("NEMO_RESID_WLAG", "0")) if wlag is None else wlag
        assert self.ncol % chunk == 0
        self.slots = placement(mesh, per_bank)
        self.cores = [self.slots[k][m] for m in range(per_bank) for k in range(self.G)]
        self.noc = {(c.x, c.y): mesh.worker_core_from_logical_core(c) for c in self.cores}
        self._desc = {}

    def cb_end(self, nr: int, write: bool, ufp32: bool = False) -> int:
        """End address (exclusive) of the program's static CBs on every core: allocator L1 base + their sizes."""
        if (nr, write, ufp32) not in self._desc:
            self._desc[(nr, write, ufp32)] = self._build(nr, write, ufp32)
        cbs = self._desc[(nr, write, ufp32)][1]
        base = ttnn._ttnn.device.GetAllocatorBaseAddress(self.mesh, ttnn.BufferType.L1)
        return base + sum(-(-c.total_size // 32) * 32 for c in cbs)

    # ------------------------------------------------------------------ program descriptors
    def _build(self, nr: int, write: bool, ufp32: bool):
        G, B, nb, ncol = self.G, self.B, self.nbuf, self.ncol
        rs = crs(self.cores)
        named = [("nreads", nr), ("write", int(write)), ("ncol", ncol), ("chunk", B), ("group", G), ("wt", WT),
                 ("u_bytes", 4096 if ufp32 else 2048), ("abl", self.abl), ("nbuf", nb),
                 ("wlag", self.wlag)]
        cbs = []

        def cb(i, dt, pages):
            cbs.append(ttnn.CBDescriptor(total_size=pages * TB[dt], core_ranges=rs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TB[dt])]))

        cb(CB_X, FP, 3 * B * nb)
        fp32_cbs = [CB_X]
        if write:
            cb(CB_U, FP if ufp32 else BF, B * nb)
            cb(CB_XO, FP, 3 * B * nb)
            if ufp32:
                fp32_cbs.append(CB_U)
        sems = []
        if nr:
            cb(CB_A, FP, nr * ncol)
            cb(CB_SQ, FP, nr * ncol)
            cb(CB_TMP, FP, 1)
            cb(CB_PART, FP, nr)
            cb(CB_LAND, FP, 2 * nr * G)
            cb(CB_RS, FP, nr)
            cb(CB_G, FP, nr * ncol)
            cb(CB_H, BF, B * nb)
            fp32_cbs += [CB_A, CB_SQ, CB_TMP, CB_LAND, CB_RS, CB_G]
            sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=rs, initial_value=0) for i in range(2)]
        rd, wr, cp = {0: [], 1: []}, {0: [], 1: []}, []
        noc = self.read_noc if self.read_noc != "auto" else ("mix" if write else "0")
        for m in range(self.NG):
            n1 = int(noc == "1" or (noc == "mix" and m % 2 == 1))
            peers = []
            for k in range(G):
                v = self.noc[(self.slots[k][m].x, self.slots[k][m].y)]
                peers += [v.x, v.y]
            for k in range(G):
                c = self.slots[k][m]
                rd[n1].append((c, [k, m]))
                wr[n1].append((c, [k, m] + peers))
                cp.append((c, [k, m]))
        cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=True,
                                          math_approx_mode=False, dst_full_sync_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes

        def kd(name, rt, ncommon, config):
            return ttnn.KernelDescriptor(kernel_source=str(KDIR / name),
                                         source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                         core_ranges=crs([c for c, _ in rt]), compile_time_args=[],
                                         named_compile_time_args=named, defines=[], runtime_args=rt,
                                         common_runtime_args=[0] * ncommon, config=config)

        def dm(proc, noc):
            return ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc)

        N0, N1 = ttnn.NOC.NOC_0, ttnn.NOC.NOC_1
        R0, R1 = ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1
        krs = [kd("reader.cpp", rd[n], 8, dm(R1, N1 if n else N0)) for n in (0, 1) if rd[n]]
        kws = [kd("writer.cpp", wr[n], 7, dm(R0, N0 if n else N1)) for n in (0, 1) if wr[n]]
        return (krs, kws, kd("compute.cpp", cp, 2 + 14, cc)), cbs, sems

    # ------------------------------------------------------------------ launch
    def __call__(self, xs, u=None, w=None, reads=()):
        """xs: the 3 fp32 streams (updated in place when u is given, with w.ret / w.wr); reads: [(c[3], Norm)].
        Returns the list of h tensors (bf16, X's shape)."""
        nr = len(reads)
        assert nr <= 2 and (u is not None or nr > 0)
        x0 = xs[0]
        Rp = x0.padded_shape[-2]
        assert Rp % 32 == 0 and x0.padded_shape[-1] == D
        for t in list(xs) + ([u] if u is not None else []):
            mc = t.memory_config()
            assert t.layout == ttnn.TILE_LAYOUT and mc.buffer_type == ttnn.BufferType.DRAM and \
                mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, mc
            assert t.padded_shape[-2] == Rp and t.padded_shape[-1] == D, (t.padded_shape, x0.padded_shape)
        for t in xs:
            assert t.dtype == FP
        ufp32 = u is not None and u.dtype == FP
        assert u is None or u.dtype in (FP, BF)
        key = (nr, u is not None, ufp32)
        if key not in self._desc:
            self._desc[key] = self._build(*key)
            from .gdp.chunked import l1_cb_budget  # usable top (allocator base + bank size) - 320 KB

            base = ttnn._ttnn.device.GetAllocatorBaseAddress(self.mesh, ttnn.BufferType.L1)
            used, budget = self.cb_end(*key) - base, l1_cb_budget(self.mesh)
            assert used <= budget, (
                f"residual program {key}: static CBs {used} B > budget {budget} B (usable L1 top - 320 KB; "
                "L1 contract, doc/DESIGN.md)")
        (krs, kws, kc), cbs, sems = self._desc[key]
        outs = [ttnn.allocate_tensor_on_device(x0.shape, BF, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
                for _ in range(nr)]
        R = Rp // 32
        A = lambda t: t.buffer_address() if t is not None else 0  # noqa: E731
        g = [A(n.tiles) for _, n in reads] + [0] * (2 - nr)
        for kr in krs:
            kr.common_runtime_args = [R, self.NG, A(xs[0]), A(xs[1]), A(xs[2]), A(u)] + g
        for kw in kws:
            kw.common_runtime_args = [R, self.NG, A(xs[0]), A(xs[1]), A(xs[2])] + [A(o) for o in outs] + [0] * (2 - nr)
        ret = list(w.ret) if u is not None else [1.0] * 3
        wrf = list(w.wr) if u is not None else [0.0] * 3
        cs = [list(f) for f, _ in reads] + [[0.0] * 3] * (2 - nr)
        coef = ret + wrf + cs[0] + cs[1] + [1.0 / D, ckpt.EPS]
        kc.common_runtime_args = [R, self.NG] + [f32bits(v) for v in coef]
        pd = ttnn.ProgramDescriptor(kernels=krs + kws + [kc], semaphores=sems, cbs=cbs)
        io = list(xs) + ([u] if u is not None else []) + [n.tiles for _, n in reads] + outs
        ttnn.generic_op(io, pd)
        return outs


_KERNELS = {}


def kernels(mesh) -> ResidualKernels:
    """One ResidualKernels per open mesh (keyed by MeshDevice.id(): device() returns a new wrapper each call)."""
    key = mesh.id()
    if key not in _KERNELS:
        _KERNELS[key] = ResidualKernels(mesh)
    return _KERNELS[key]


def _ttnn_read(xs, f, norm, out_dtype=BF):
    from .common import compute_cfg

    a = ttnn.multiply(xs[0], f[0])
    a = ttnn.add(a, ttnn.multiply(xs[1], f[1]))
    a = ttnn.add(a, ttnn.multiply(xs[2], f[2]))
    nw = norm.rm if isinstance(norm, Norm) else norm
    h = ttnn.rms_norm(a, epsilon=ckpt.EPS, weight=nw, compute_kernel_config=compute_cfg("hifi4"))
    ttnn.deallocate(a)
    return ttnn.typecast(h, out_dtype) if h.dtype != out_dtype else h


class Streams:
    """The 3 residual streams of a [T, D] activation, fp32, replicated on every chip (glue.Streams API).
    backend "fused" (default) runs the residual_kernels programs; "ttnn" the op-by-op path."""

    def __init__(self, xs, backend=None):
        self.xs = list(xs)
        self.backend = backend or os.environ.get("NEMO_RESID", "fused")

    @classmethod
    def from_embedding(cls, emb, backend=None):
        e = ttnn.typecast(emb, FP)
        return cls([e, ttnn.clone(e), ttnn.clone(e)], backend)

    def _k(self):
        return kernels(self.xs[0].device())

    def reads(self, reads):
        """[(c, Norm)] -> [h] (bf16)."""
        if self.backend == "ttnn":
            return [_ttnn_read(self.xs, f, n) for f, n in reads]
        return self._k()(self.xs, reads=reads)

    def read(self, f, norm, out_dtype=BF):
        if self.backend == "ttnn" or out_dtype != BF:
            return _ttnn_read(self.xs, f, norm, out_dtype)
        return self.reads([(f, norm)])[0]

    def write_read(self, w, u, reads=()):
        """X <- write(w, u), then the reads on the updated X; returns [h]."""
        if self.backend == "ttnn":
            self.write(w, u)
            return self.reads(reads)
        if u.dtype not in (FP, BF):
            u = ttnn.typecast(u, FP)
        return self._k()(self.xs, u=u, w=w, reads=reads)

    def write(self, w, u):
        if self.backend == "ttnn":
            u32 = ttnn.typecast(u, FP) if u.dtype != FP else u
            new = []
            for s in range(3):
                x = ttnn.add(ttnn.multiply(self.xs[s], w.ret[s]), ttnn.multiply(u32, w.wr[s]))
                ttnn.deallocate(self.xs[s])
                new.append(x)
            self.xs = new
            return
        self.write_read(w, u, ())

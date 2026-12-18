"""Chunked GDP prefill recurrence on device (README "Chunked recurrence kernel"; CPU model chunked_ref.py).

`ChunkedGdr(mesh)(q, k, v, g, beta, state, slot, start_pos)` -> o [1, 1, T, 384] fp32 TILE (the 6 local heads'
outputs at each token's last sub-step) and the final state written in place into `state.rec[slot]`.
  q [1, T, 768], k [1, T, 2304], v [1, T, 1152] bf16 TILE: the conv outputs (j-major columns, before l2 norm);
  g [1, 1, T, 32] fp32 TILE: log decay of head h in column h; beta [1, 1, T, 32] fp32 TILE: beta (h, j) in column
  8 + 6j + h. T % 32 == 0.
Three programs: P1 per (head, chunk) item on up to the whole grid (W, U0, A, B), P2 the serial scan on 12 cores
(head, v tile), P3 per item again (outputs).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch

import ttnn

from ..fused.program import crs
from .decode import Z_COL0

KDIR = Path(__file__).resolve().parent / "kernels" / "chunk"
H6, C = 6, 32
FP, BF = ttnn.float32, ttnn.bfloat16
TB = {FP: 4096, BF: 2048}
# NEMO_GDP_LO_BF16 (default 1 after gdp_lobf: o / state relerr identical, 1.960e-3 / 1.422e-3 at T=4096; P3 0.96 ->
# 0.89 ms at 8192 chunked, 1.15 -> 1.04 in gdp_prefill): Sc holds S^T_c per item as its hi part (8 fp32 tiles,
# tf32-exact) and Scl its lo part (8 bf16 tiles: lo is ~2^-11 of S, so bf16 keeps S to ~2^-20; P3 is DRAM-bound and S
# was 64 of its 168 KB per item). Off: Sc holds hi (8 tiles) and lo (8 tiles) in fp32 (GC_LO_BF16 in the kernels).
LO_BF16 = os.environ.get("NEMO_GDP_LO_BF16", "1") == "1"
WY_TILES, SC_TILES = 42, (8 if LO_BF16 else 16)

# (id, dtype, pages) per phase (kernels/chunk/chunk_cbs.h)
P1_CBS = [(0, BF, 24), (1, BF, 12), (2, FP, 2), (3, FP, 3), (4, FP, 12), (5, FP, 4), (6, FP, 7), (7, FP, 6), (8, FP, 6),
          (10, FP, 12), (11, FP, 6), (12, FP, 6), (13, FP, 3), (14, FP, 3), (15, FP, 12), (16, FP, 6), (17, FP, 12),
          (18, FP, 6), (19, FP, 16), (20, FP, 8), (21, FP, 4), (22, FP, 4), (23, FP, 3), (24, FP, 12), (25, FP, 6),
          (26, FP, 6), (29, FP, 14), (30, BF, 12)]
P1_FP32 = (29,)
P2_CBS = [(1, FP, 32), (2, FP, 8), (3, FP, 4), (4, FP, 4), (5, FP, 8), (6, FP, 4)] + ([(7, BF, 8)] if LO_BF16 else [])
P2_FP32 = (0, 2, 6)
P3_CBS = [(0, BF, 24), (2, FP, 1), (4, FP, 12), (6, FP, 1), (8, FP, 3), (9, FP, 12), (10, FP, 12), (11, FP, 8),
          (12, BF if LO_BF16 else FP, 8), (13, FP, 6), (15, FP, 3), (16, FP, 2), (17, FP, 12), (18, FP, 6), (21, FP, 4), (22, FP, 4),
          (26, FP, 1), (27, BF, 8), (29, FP, 8), (30, BF, 12)]
P3_FP32 = (28, 29)
# GDP_FUSE_NORM: + z (bf16), o_norm tiles, p / sum p^2; the output p in bf16
P3N_CBS = [x for x in P3_CBS if x[0] != 16] + [(3, BF, 4), (5, FP, 4), (16, BF, 4), (19, FP, 3)]
# NEMO_GDP_P3_DB=1 (opt-in until its device check): P3's per-item inputs S hi (11), S lo (12), W (17), U (18) double
# buffered (+136 KB with fp32 lo), so the reader fetches item i+1's 136 KB while item i computes (P3 is DRAM-bound:
# without the S reads 1.04 -> 0.68 ms at 8192; the item median 38 us vs mean 49 us shows the reads not overlapped).
P3_DB = os.environ.get("NEMO_GDP_P3_DB", "0") == "1"
if P3_DB:
    P3_CBS = [(i, dt, 2 * n if i in (11, 12, 17, 18) else n) for i, dt, n in P3_CBS]
    P3N_CBS = [(i, dt, 2 * n if i in (11, 12, 17, 18) else n) for i, dt, n in P3N_CBS]


def const_tiles() -> torch.Tensor:
    """kernels/chunk/chunk_compute.h C_*: ones, c <= r, c < r, I, M_1 .. M_16 (recursive inverse), Q_0 .. Q_2."""
    from .chunked_ref import masks_k

    r = torch.arange(32)
    t = [torch.ones(32, 32), torch.tril(torch.ones(32, 32)), torch.tril(torch.ones(32, 32), -1), torch.eye(32)]
    t += masks_k(32)
    t += [((32 * s + r[None, :]) <= (3 * r[:, None] + 2)).float() for s in range(3)]
    assert len(t) == 12
    return torch.cat(t)


# doc/DESIGN.md "L1 contract": decode residents own the top 320 KB of every core's L1; prefill CBs stay below it
DECODE_L1_RESERVE = 320 * 1024


def l1_cb_budget(mesh) -> int:
    """Bytes of static CBs a prefill program may place per core (from the allocator base to L1 top - 320 KB)."""
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.L1)
    return view.total_bytes_per_bank - DECODE_L1_RESERVE


def reserve_decode_l1(mesh):
    """Tests: occupy the top DECODE_L1_RESERVE bytes of every worker core's L1 (L1 buffers are placed from the top),
    as the decode residents do in serving, so a prefill program whose CBs cross into it fails here."""
    g = mesh.compute_with_storage_grid_size()
    n = g.x * g.y
    rows, cols = DECODE_L1_RESERVE // (2 * 1024), 1024
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                           ttnn.ShardSpec(grid, [rows, cols], ttnn.ShardOrientation.ROW_MAJOR))
    return ttnn.from_torch(torch.zeros(n * rows, cols, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                           layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def cb_bytes(table) -> int:
    return sum(pages * TB[dt] for _, dt, pages in table)


def _cbs(table, cores):
    rs = crs(cores)
    return [ttnn.CBDescriptor(total_size=pages * TB[dt], core_ranges=rs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TB[dt])]) for i, dt, pages in table]


def _compute_cfg(fp32_cbs=(), full_sync=False):
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=full_sync)
    if fp32_cbs:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
    return cc


# fidelity of the matmuls with the lo (tf32 remainder) parts of the state: chunk_compute.h GC_LO_FID
# HiFi2: o / state relerr identical to HiFi4 at T=4096 (2.008e-3 / 1.422e-3), P2 1.21 -> 1.10, P3 0.94 -> 0.90 ms at
# 8192; LoFi: o 2.012e-3, no faster
LO_FIDELITY = int(os.environ.get("NEMO_GDP_LO_FID", "2"))


# profiling: only this phase's kernels keep their zones (0 = all)
PROF_PHASE = int(os.environ.get("NEMO_GDP_PROF_PHASE", "0"))


def _kd(name, cores, rt, config, defines=()):
    extra = [("GC_LO_FID", str(LO_FIDELITY))] + ([("GC_LO_BF16", "1")] if LO_BF16 else [])
    if os.environ.get("NEMO_GDP_EXPT"):  # timing experiments (wrong results): chunk_compute.h GC_EXPT
        extra.append(("GC_EXPT", os.environ["NEMO_GDP_EXPT"]))
    if PROF_PHASE and not name.startswith(f"p{PROF_PHASE}_"):
        extra.append(("GC_ZONES_OFF", "1"))
    return ttnn.KernelDescriptor(kernel_source=str(KDIR / name), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                 core_ranges=crs(cores), compile_time_args=[], runtime_args=rt, config=config,
                                 defines=list(defines) + extra)


def _split(items, cores):
    """Contiguous item ranges over the cores: [(core, first, count)] (count > 0)."""
    n = min(items, len(cores))
    base, extra = divmod(items, n)
    out, first = [], 0
    for i in range(n):
        cnt = base + (1 if i < extra else 0)
        out.append((cores[i], first, cnt))
        first += cnt
    return out


class ChunkedGdr:
    def __init__(self, mesh):
        self.mesh = mesh
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.cst = ttnn.from_torch(const_tiles(), dtype=FP, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        g = mesh.compute_with_storage_grid_size()
        self.grid = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]
        self._cache = {}
        budget = l1_cb_budget(mesh)
        for name, table in (("P1", P1_CBS), ("P2", P2_CBS), ("P3", P3_CBS), ("P3N", P3N_CBS)):
            assert cb_bytes(table) <= budget, f"chunked {name}: CBs {cb_bytes(table)} B > L1 budget {budget} B"
        self.l1_margin = budget - max(cb_bytes(t) for t in (P1_CBS, P2_CBS, P3_CBS, P3N_CBS))

    @staticmethod
    def _dram(t, dtype):
        if t.layout != ttnn.TILE_LAYOUT:
            t = ttnn.to_layout(t, ttnn.TILE_LAYOUT)
        if t.dtype != dtype:
            t = ttnn.typecast(t, dtype)
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            t = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
        return t

    def _alloc(self, shape, dtype=FP):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.TILE_LAYOUT, self.mesh,
                                              ttnn.DRAM_MEMORY_CONFIG)

    def _descs(self, T, fused=False):
        """Kernel and CB descriptors of the three programs for T tokens, cached: per-core args (item ranges) are
        static; the tensor addresses are common args set per call (building the descriptors took ~0.5 ms host time
        per call)."""
        if (T, fused) in self._cache:
            return self._cache[(T, fused)]
        dn = [("GDP_FUSE_NORM", "1")] if fused else []
        nch = T // C
        sp = _split(H6 * nch, self.grid)
        cores = [c for c, _, _ in sp]
        cores2 = self.grid[:H6 * 2]
        p2rt = [(c, list(divmod(i, 2)) + [nch]) for i, c in enumerate(cores2)]
        d = dict(
            p1=([_kd("p1_reader.cpp", cores, [(c, [nch, f, n]) for c, f, n in sp], ttnn.ReaderConfigDescriptor()),
                 _kd("p1_writer.cpp", cores, [(c, [nch, f, n]) for c, f, n in sp], ttnn.WriterConfigDescriptor()),
                 _kd("p1_compute.cpp", cores, [(c, [n]) for c, _, n in sp], _compute_cfg(P1_FP32))],
                _cbs(P1_CBS, cores)),
            p2=([_kd("p2_reader.cpp", cores2, p2rt, ttnn.ReaderConfigDescriptor()),
                 _kd("p2_writer.cpp", cores2, p2rt, ttnn.WriterConfigDescriptor()),
                 _kd("p2_compute.cpp", cores2, [(c, [nch]) for c in cores2], _compute_cfg(P2_FP32, full_sync=True))],
                _cbs(P2_CBS, cores2)),
            p3=([_kd("p3_reader.cpp", cores, [(c, [nch, f, n]) for c, f, n in sp], ttnn.ReaderConfigDescriptor(), dn),
                 _kd("p3_writer.cpp", cores, [(c, [nch, f, n]) for c, f, n in sp], ttnn.WriterConfigDescriptor(), dn),
                 _kd("p3_compute.cpp", cores, [(c, [n]) for c, _, n in sp], _compute_cfg(P3_FP32), dn)],
                _cbs(P3N_CBS if fused else P3_CBS, cores)),
        )
        self._cache[(T, fused)] = d
        return d

    def programs(self, q, k, v, g, beta, rec, slot, start_pos, wy, sc, scl, o, norm=None, n_valid=None):
        A = lambda t: t.buffer_address()  # noqa: E731
        d = self._descs(q.shape[-2], norm is not None)
        nv = q.shape[-2] if n_valid is None else n_valid  # tokens >= nv: g, beta read as 0 (runtime)
        p3n = [] if norm is None else [A(norm[0]), norm[0].shape[-1] // 32, Z_COL0 // 32, A(norm[1])]
        common = dict(
            p1=[[A(k), A(v), A(self.cst)], [A(wy), A(g), A(beta), nv], []],
            p2=[[A(wy), A(rec), 0xFFFFFFFF if start_pos == 0 else slot * H6 * 8], [A(sc), A(rec), slot * H6 * 8, A(scl)], []],
            p3=[[A(k), A(q), A(self.cst), A(wy), A(sc), A(scl)] + p3n, [A(o), A(g), nv], []],
        )
        out = []
        for p in ("p1", "p2", "p3"):
            kds, cbs = d[p]
            for kd, ca in zip(kds, common[p]):
                kd.common_runtime_args = ca
            out.append(ttnn.ProgramDescriptor(kernels=kds, semaphores=[], cbs=cbs))
        return out

    def __call__(self, q, k, v, g, beta, state, slot, start_pos, timer=None, norm=None, n_valid=None):
        """norm = (proj [1, 1, T, PROJ_W] bf16, o_norm tiles [12 * 32, 32] fp32): the output stage also applies the
        gate and RMSNorm and returns p [1, 1, T, 384] bf16 (the wo input) instead of o (fp32).
        n_valid: tokens >= n_valid are padding; the kernels read their g and beta as 0 (a runtime arg)."""
        mark = timer or (lambda name: None)
        # the kernels read DRAM-interleaved tiles: bf16 q, k, v; fp32 gates
        want = ((q, ttnn.bfloat16), (k, ttnn.bfloat16), (v, ttnn.bfloat16), (g, FP), (beta, FP))
        q, k, v, g, beta = (self._dram(t, dt) for t, dt in want)
        T = q.shape[-2]
        assert T % C == 0
        nch = T // C
        wy = self._alloc([H6 * nch * WY_TILES * 32, 32])
        sc = self._alloc([H6 * nch * SC_TILES * 32, 32])
        scl = self._alloc([H6 * nch * SC_TILES * 32, 32], BF) if LO_BF16 else sc
        o = self._alloc([1, 1, T, H6 * 64], BF if norm is not None else FP)
        t0 = time.perf_counter()
        if norm is not None:
            norm = (self._dram(norm[0], BF), norm[1])
        p1, p2, p3 = self.programs(q, k, v, g, beta, state.rec, slot, start_pos, wy, sc, scl, o, norm, n_valid)
        t_build = time.perf_counter() - t0

        sync = os.environ.get("GDP_CHUNK_SYNC") == "1"

        def run(desc, io, name=""):
            if sync:
                print(f"[chunked] launch {name}", flush=True)
            ttnn.generic_op(io, desc)
            if PROF_PHASE:  # drain the device profiler after each phase (its per-core buffers hold about one)
                ttnn.ReadDeviceProfiler(self.mesh)
            if sync:
                ttnn.synchronize_device(self.mesh)
                print(f"[chunked] done {name}", flush=True)

        t0 = time.perf_counter()
        run(p1, [k, v, g, beta, self.cst, wy], "p1")
        t_p1 = time.perf_counter() - t0
        mark("rec-p1")
        run(p2, [wy, state.rec, sc, scl], "p2")
        mark("rec-p2")
        run(p3, [k, q, g, self.cst, wy, sc, scl, o] + ([] if norm is None else list(norm)), "p3")
        mark("rec-p3")
        if os.environ.get("GDP_CHUNK_HOSTTIME") == "1":
            print(f"[chunked] host: descriptors {t_build * 1e3:.2f} ms, p1 generic_op {t_p1 * 1e3:.2f} ms", flush=True)
        if getattr(self, "keep", False):  # diagnostics (tests/test_gdp_chunked_diag.py)
            self.kept = (wy, sc, scl)
        else:
            ttnn.deallocate(wy)
            ttnn.deallocate(sc)
            if LO_BF16:
                ttnn.deallocate(scl)
        return o

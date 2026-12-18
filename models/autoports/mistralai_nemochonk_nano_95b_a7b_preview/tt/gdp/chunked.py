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
from pathlib import Path

import torch

import ttnn

from ..fused.program import crs

KDIR = Path(__file__).resolve().parent / "kernels" / "chunk"
H6, C = 6, 32
FP, BF = ttnn.float32, ttnn.bfloat16
TB = {FP: 4096, BF: 2048}
WY_TILES, SC_TILES = 42, 8

# (id, dtype, pages, unpack-to-dest fp32)
P1_CBS = [(0, BF, 24), (1, BF, 12), (2, FP, 4), (3, FP, 8), (4, FP, 5), (5, FP, 1), (6, FP, 4), (7, FP, 3),
          (8, FP, 1), (9, FP, 12), (10, FP, 12), (11, FP, 9), (12, FP, 9), (13, FP, 9), (14, FP, 9), (15, FP, 12),
          (16, FP, 6), (17, FP, 12), (18, FP, 6), (19, FP, 16), (20, FP, 8), (21, FP, 4), (22, FP, 4), (23, FP, 1),
          (24, FP, 12), (25, FP, 6), (26, FP, 1)]
P2_CBS = [(0, FP, 4), (1, FP, 32), (2, FP, 8), (3, FP, 4), (4, FP, 4), (5, FP, 4), (6, FP, 4)]
P2_FP32 = (0, 2, 6)
P3_CBS = [(0, BF, 24), (2, FP, 2), (3, FP, 2), (4, FP, 5), (5, FP, 1), (6, FP, 1), (8, FP, 1), (9, FP, 12),
          (10, FP, 12), (11, FP, 8), (12, FP, 8), (13, FP, 6), (15, FP, 3), (16, FP, 2), (17, FP, 12), (18, FP, 6),
          (21, FP, 4), (22, FP, 4), (23, FP, 1), (26, FP, 1), (27, BF, 8), (28, FP, 8)]
P3_FP32 = (28,)


def const_tiles() -> torch.Tensor:
    t = torch.zeros(5, 32, 32)
    t[0] = 1.0
    t[1] = torch.tril(torch.ones(32, 32))
    t[2] = torch.tril(torch.ones(32, 32), -1)
    t[3] = torch.eye(32)
    t[4, :, 31] = 1.0
    return t.reshape(5 * 32, 32)


def selector_tiles() -> torch.Tensor:
    t = torch.zeros(32, 32, 32)
    for c in range(32):
        t[c, c, :] = 1.0
    return t.reshape(32 * 32, 32)


def _cbs(table, cores):
    rs = crs(cores)
    return [ttnn.CBDescriptor(total_size=pages * TB[dt], core_ranges=rs, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=TB[dt])]) for i, dt, pages in table]


def _compute_cfg(fp32_cbs=()):
    cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                      fp32_dest_acc_en=True, dst_full_sync_en=False)
    if fp32_cbs:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in fp32_cbs:
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cc.unpack_to_dest_mode = modes
    return cc


def _kd(name, cores, rt, config):
    return ttnn.KernelDescriptor(kernel_source=str(KDIR / name), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                                 core_ranges=crs(cores), compile_time_args=[], runtime_args=rt, config=config)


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
        self.sel = ttnn.from_torch(selector_tiles(), dtype=FP, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
        g = mesh.compute_with_storage_grid_size()
        self.grid = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)]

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

    def _alloc(self, shape):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), FP, ttnn.TILE_LAYOUT, self.mesh,
                                              ttnn.DRAM_MEMORY_CONFIG)

    def programs(self, q, k, v, g, beta, rec, slot, start_pos, wy, sc, o):
        T = q.shape[-2]
        nch = T // C
        items = H6 * nch
        A = lambda t: t.buffer_address()  # noqa: E731
        # P1
        sp = _split(items, self.grid)
        cores = [c for c, _, _ in sp]
        p1 = ttnn.ProgramDescriptor(kernels=[
            _kd("p1_reader.cpp", cores, [(c, [A(k), A(v), A(g), A(beta), A(self.sel), A(self.cst), nch, f, n])
                                         for c, f, n in sp], ttnn.ReaderConfigDescriptor()),
            _kd("p1_writer.cpp", cores, [(c, [A(wy), f, n]) for c, f, n in sp], ttnn.WriterConfigDescriptor()),
            _kd("p1_compute.cpp", cores, [(c, [n]) for c, _, n in sp], _compute_cfg()),
        ], semaphores=[], cbs=_cbs(P1_CBS, cores))
        # P2
        cores2 = self.grid[:H6 * 2]
        s0 = 0xFFFFFFFF if start_pos == 0 else slot * H6 * 8
        rd, wr, cp = [], [], []
        for i, c in enumerate(cores2):
            h, vt = divmod(i, 2)
            rd.append((c, [A(wy), A(rec), h, vt, nch, s0 if s0 == 0xFFFFFFFF else s0 + h * 8]))
            wr.append((c, [A(sc), A(rec), h, vt, nch, slot * H6 * 8 + h * 8]))
            cp.append((c, [nch]))
        p2 = ttnn.ProgramDescriptor(kernels=[
            _kd("p2_reader.cpp", cores2, rd, ttnn.ReaderConfigDescriptor()),
            _kd("p2_writer.cpp", cores2, wr, ttnn.WriterConfigDescriptor()),
            _kd("p2_compute.cpp", cores2, cp, _compute_cfg(P2_FP32)),
        ], semaphores=[], cbs=_cbs(P2_CBS, cores2))
        # P3
        p3 = ttnn.ProgramDescriptor(kernels=[
            _kd("p3_reader.cpp", cores, [(c, [A(k), A(q), A(g), A(self.sel), A(self.cst), A(wy), A(sc), nch, f, n])
                                         for c, f, n in sp], ttnn.ReaderConfigDescriptor()),
            _kd("p3_writer.cpp", cores, [(c, [A(o), nch, f, n]) for c, f, n in sp], ttnn.WriterConfigDescriptor()),
            _kd("p3_compute.cpp", cores, [(c, [n]) for c, _, n in sp], _compute_cfg(P3_FP32)),
        ], semaphores=[], cbs=_cbs(P3_CBS, cores))
        return p1, p2, p3

    def __call__(self, q, k, v, g, beta, state, slot, start_pos, timer=None):
        mark = timer or (lambda name: None)
        # the kernels read DRAM-interleaved tiles: bf16 q, k, v; fp32 gates
        want = ((q, ttnn.bfloat16), (k, ttnn.bfloat16), (v, ttnn.bfloat16), (g, FP), (beta, FP))
        q, k, v, g, beta = (self._dram(t, dt) for t, dt in want)
        T = q.shape[-2]
        assert T % C == 0
        nch = T // C
        wy = self._alloc([H6 * nch * WY_TILES * 32, 32])
        sc = self._alloc([H6 * nch * SC_TILES * 32, 32])
        o = self._alloc([1, 1, T, H6 * 64])
        p1, p2, p3 = self.programs(q, k, v, g, beta, state.rec, slot, start_pos, wy, sc, o)

        sync = os.environ.get("GDP_CHUNK_SYNC") == "1"

        def run(desc, io, name=""):
            if sync:
                print(f"[chunked] launch {name}", flush=True)
            ttnn.generic_op(io, desc)
            if sync:
                ttnn.synchronize_device(self.mesh)
                print(f"[chunked] done {name}", flush=True)

        run(p1, [k, v, g, beta, self.sel, self.cst, wy], "p1")
        mark("rec-p1")
        run(p2, [wy, state.rec, sc], "p2")
        mark("rec-p2")
        run(p3, [k, q, g, self.sel, self.cst, wy, sc, o], "p3")
        mark("rec-p3")
        if getattr(self, "keep", False):  # diagnostics (tests/test_gdp_chunked_diag.py)
            self.kept = (wy, sc)
        else:
            ttnn.deallocate(wy)
            ttnn.deallocate(sc)
        return o

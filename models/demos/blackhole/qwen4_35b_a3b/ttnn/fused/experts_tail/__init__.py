# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B2-EXPERTS P3 R1: the routed-experts TAIL as ONE generic_op, replacing ``fill`` + ``deepseek_moe_fast_reduce_nc_fused`` (+ the
combine add with the shared-expert partial).

    out[t, :] = TRIM * sum_k owned(idx[t,k]) * score[t,k] * stack[k][t, :]   [+ shared[t, :]]

``stack`` is the tilized combine buffer of ``StockExperts`` (``ttnn.tilize`` of the HEIGHT_SHARDED L1 [k*T, H] buffer, one slot per
shard), ``idx_l1`` / ``scores_l1`` the drain-core L1 routing shards ``moe_compute`` already reads.  ``owned`` (the expert is one of
this chip's ``local_n``) is decided here from ``idx``, so stale rows of the combine buffer (slots whose expert is another chip's) are
multiplied by an exact 0 and the 7.4 us zero-fill is not needed; ``TRIM`` (1/0.991 for LoFi) is applied to the kept scores.
Compute and writer kernels are the stock fast-reduce ones (hardware MAC with a column-broadcast score tile), only the reader is new
(``kernels/xt_reader.cpp``: no semaphore, no multicast, no cross-core flag).  Design + sync table: $PROGRAM/b2/b2-experts/RESULT.md.
"""

from __future__ import annotations

from pathlib import Path

import torch

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"
# stock kernels, same files the stock op loads (paths relative to the tt-metal root, as in its program factory)
_RED = "ttnn/cpp/ttnn/operations/experimental/reduction/"
STOCK_COMPUTE = _RED + "deepseek_moe_fast_reduce_nc_fused/device/kernels/deepseek_moe_fast_reduce_nc_fused_compute.cpp"
STOCK_WRITER = _RED + "deepseek_moe_fast_reduce_nc/device/kernels/deepseek_moe_fast_reduce_nc_writer.cpp"
PACK_WRITER = str(
    KERNEL_DIR / "xt_pack_writer.cpp"
)  # F-HC PACK: the stock writer's job, but into the packed all-reduce payload (ttnn/fused/ar_pack)
TILE = 32
TILE_BYTES = 2048
ROW_BYTES = 16  # one routing row = top_k (8) u16, the L1-aligned page of the routing shards
# B5-RINGLITE: ``local_lo`` is a COMPILE-time arg of the reader, so a mesh whose devices hold different expert slices needs one program per
# device (a MeshProgramDescriptor). ``ttnn/mesh_slices.py`` sets this to the per-device first owned expert (mesh column order); None = SPMD.
PER_DEVICE_LOCAL_LO: list[int] | None = None
FOLD_MAX_LIVE = (
    8  # b-fold: faces 0/1 only (rows 0..7 of a tile), and the shard-core fan-in grows with B (RESULT.md F-MOE)
)
ZERO_PAGE_BYTES = 512


def fold_regions(live: int):
    """Byte ranges of one 2048 B act tile in the fold: (live rows read, zeroed) as ``(start, stop)`` lists.  Live row t = face 0 row t
    (cols 0..15, bytes ``32 t``) and face 1 row t (cols 16..31, bytes ``512 + 32 t``), 32 B each; everything else is zeroed in chunks of at
    most ``ZERO_PAGE_BYTES``.  Mirror of the loops in ``xt_reader.cpp`` (the CPU test checks that they partition the tile).
    """
    assert 1 <= live <= FOLD_MAX_LIVE
    reads = [(32 * t, 32 * t + 32) for t in range(live)] + [(512 + 32 * t, 512 + 32 * t + 32) for t in range(live)]
    zeros = [(32 * live, 512)]
    start = 512 + 32 * live
    while start < TILE_BYTES:
        zeros.append((start, min(start + ZERO_PAGE_BYTES, TILE_BYTES)))
        start += ZERO_PAGE_BYTES
    return reads, zeros


def emulate_fold_tile(rows: torch.Tensor, live: int, c: int):
    """Host mirror of one act tile of the fold: ``rows`` = the RM combine rows of ONE slot [32, H] bf16, tile column ``c``.  Returns the
    [32, 32] tile the device ends up with in rows < ``live`` (dead rows zero), built through the face byte layout (not through a tilize).
    """
    buf = bytearray(TILE_BYTES)
    seg = rows[:live, c * 32 : c * 32 + 32].contiguous().view(torch.int16)  # [live, 32]
    for t in range(live):
        raw = seg[t].numpy().tobytes()
        buf[32 * t : 32 * t + 32] = raw[:32]  # face 0 row t
        buf[512 + 32 * t : 512 + 32 * t + 32] = raw[32:]  # face 1 row t
    faces = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(4, 16, 16)
    return torch.cat([torch.cat([faces[0], faces[1]], 1), torch.cat([faces[2], faces[3]], 1)], 0)


def trim_constant(trim: float) -> int:
    """Compile arg of the reader: round((trim - 1) * 2^20); 0 = off."""
    return int(round((trim - 1.0) * (1 << 20)))


def emulate_score_tiles(idx, scores, local_lo, local_n, trim_k, has_shared):
    """Host mirror of the reader's score-tile build: [k_total, 32, 32] bf16 whose column 0 holds the weights and whose other columns
    are zero (the device leaves them undefined, the column broadcast reads column 0 only).  Pure integer math on the bf16 bits.
    """
    t_n, k_n = idx.shape
    k_total = k_n + (1 if has_shared else 0)
    b = scores.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
    if trim_k:
        b = b + torch.where(b != 0, ((128 + (b & 127)) * trim_k + (1 << 19)) >> 20, torch.zeros_like(b))
    owned = ((idx.to(torch.int64) - local_lo) & 0xFFFFFFFF) < local_n
    w = torch.where(owned, b, torch.zeros_like(b)).to(torch.int16).view(torch.bfloat16)  # [T, K]
    tiles = torch.zeros(k_total, 32, 32, dtype=torch.bfloat16)
    tiles[:k_n, :, 0] = w.t()
    if has_shared:
        tiles[k_n, :, 0] = 1.0
    return tiles


class RoutedTail:
    """``__call__(stack, idx_l1, scores_l1, shared=None) -> out`` ([1,1,32,H] bf16 TILE, persistent, DRAM interleaved).

    ``fold_live`` = B (1..8, default 0 = off): ``stack`` is then the ROW_MAJOR combine buffer [k*T, H] (no ``ttnn.tilize`` before the tail) and the
    reader builds each act tile from the B live rows (``xt_reader.cpp``); rows >= B of the output are the shared partial's rows only.
    """

    def __init__(
        self, mesh, geo, trim: float = 1.0, with_shared: bool = False, grid=(8, 8), out_mem=None, fold_live: int = 0
    ):
        assert geo.tokens == TILE and geo.hidden % TILE == 0 and geo.top_k * 2 <= 32
        assert 0 <= fold_live <= FOLD_MAX_LIVE, f"fold_live (B live rows) must be 0 (off) or 1..{FOLD_MAX_LIVE}"
        self.fold_live = (
            fold_live  # >0: ``stack`` is the ROW_MAJOR combine buffer, the tilize op is gone (F-MOE b-fold)
        )
        self.mesh, self.geo, self.trim, self.with_shared = mesh, geo, trim, with_shared
        self.wt = geo.hidden // TILE
        assert grid[0] * grid[1] == self.wt, "one output tile per core"
        self.grid = grid
        self.k_total = geo.top_k + (1 if with_shared else 0)
        self.cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid[0] - 1, grid[1] - 1))])
        self.pack = None  # B live users (2 / 4 / 8 / 16): the writer packs the output for the all-reduce; set around ONE call by ``ConverterLayer.moe`` (F-HC PACK)
        self._packed = {}
        self.out = ttnn.from_torch(
            torch.zeros(1, 1, geo.tokens, geo.hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=out_mem or ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def packed_out(self, users: int):
        """F-HC PACK: the persistent packed payload ``[1,1,32,64 users]`` (``ar_pack`` layout) the tail writes when ``self.pack == users`` (lazily built)."""
        if users not in self._packed:
            self._packed[users] = ttnn.from_torch(
                torch.zeros(1, 1, TILE, 64 * users),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._packed[users]

    def _cb(self, index, page, pages):
        return ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=self.cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=ttnn.bfloat16, page_size=page)],
        )

    def __call__(self, stack, idx_l1, scores_l1, shared=None):
        g, kt = self.geo, self.k_total
        assert (stack.layout == ttnn.ROW_MAJOR_LAYOUT) == bool(
            self.fold_live
        ), "fold_live <=> `stack` is the ROW_MAJOR combine buffer"
        if self.with_shared:
            assert shared is not None
        else:
            shared = stack  # accessor args only, never read
        cb_act, cb_scores, cb_rm, cb_zero, cb_out = 0, 1, 2, 3, 16
        out = self.packed_out(self.pack) if self.pack else self.out
        cbs = [
            self._cb(cb_act, TILE_BYTES, 2 * kt),
            self._cb(cb_scores, TILE_BYTES, kt),
            self._cb(cb_rm, ROW_BYTES, 2 * g.tokens),
            self._cb(cb_out, TILE_BYTES, 2),
        ]
        if self.fold_live:
            cbs.append(self._cb(cb_zero, ZERO_PAGE_BYTES, 1))
        n = self.grid[0] * self.grid[1]
        reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for y in range(self.grid[1]):
            for x in range(self.grid[0]):
                c = y * self.grid[0] + x
                reader_rt[x][y] = [
                    stack.buffer_address(),
                    idx_l1.buffer_address(),
                    scores_l1.buffer_address(),
                    shared.buffer_address(),
                    c,
                ]
                writer_rt[x][y] = [c, out.buffer_address()] if self.pack else [c, c + n, 0, c, out.buffer_address()]
                compute_rt[x][y] = [c]

        def reader_ct_for(local_lo):
            ct = [cb_act, cb_scores, cb_rm, g.tokens, g.top_k, self.wt, local_lo, g.local_experts]
            ct += [trim_constant(self.trim), 1 if self.with_shared else 0, ROW_BYTES]
            for t in (stack, idx_l1, scores_l1, shared):
                ct += ttnn.TensorAccessorArgs(t).get_compile_time_args()
            return ct + [self.fold_live, cb_zero]

        writer_ct = [cb_out, self.pack] if self.pack else [cb_out, TILE_BYTES, n, self.wt, self.wt, 1, TILE_BYTES]
        writer_ct += ttnn.TensorAccessorArgs(out).get_compile_time_args()
        compute_ct = [1, kt, kt, cb_act, cb_scores, cb_out, n, self.wt, 1]
        dm = ttnn.DataMovementConfigDescriptor

        def program_for(local_lo):
            kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "xt_reader.cpp"),
                    core_ranges=self.cores,
                    compile_time_args=reader_ct_for(local_lo),
                    runtime_args=reader_rt,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=PACK_WRITER if self.pack else STOCK_WRITER,
                    core_ranges=self.cores,
                    compile_time_args=writer_ct,
                    runtime_args=writer_rt,
                    config=dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=STOCK_COMPUTE,
                    core_ranges=self.cores,
                    compile_time_args=compute_ct,
                    runtime_args=compute_rt,
                    defines=[("FP32_DEST_ACC_EN", "1")],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                    ),
                ),
            ]
            return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)

        io = [stack, idx_l1, scores_l1, shared, out]
        if PER_DEVICE_LOCAL_LO is None:
            return ttnn.generic_op(io, program_for(g.local_lo))
        mpd = ttnn.MeshProgramDescriptor()
        for col, lo in enumerate(
            PER_DEVICE_LOCAL_LO
        ):  # mesh (1, N): device column col holds the experts [lo, lo + local_experts)
            m = ttnn.MeshCoordinate(0, col)
            mpd[ttnn.MeshCoordinateRange(m, m)] = program_for(lo)
        return ttnn.generic_op(io, mpd)

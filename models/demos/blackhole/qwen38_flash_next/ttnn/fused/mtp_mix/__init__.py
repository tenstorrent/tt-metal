# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mtp_mix``: the MTP input mixer as ONE program with one kind of collective, for one token row (the draft steps), the
verify's four alignment rows or two users' eight (four users' sixteen: twice, the second half into the first's tiles).

    out_b = (g_h x h_b) W_hidden / rms(h) + (g_e x e) W_embedding / rms(e)        per token row, rms over all branches

The two rms are scalars of a token row, so the rows travel and are multiplied before anyone knows them:

1. worker j (20 of them) has local tile column j of ``h`` and ``e``: it scales it by gamma, posts it to the hub with its row
   sums of squares, and reads its weight run (output column j of both matrices) meanwhile;
2. the hub (row_ccl's core, slots and counters) gathers the rows, one round per :func:`groups` group, and multicasts each
   device's slice to the workers as it lands; the devices' sums travel behind the last slice;
3. worker j multiplies the groups as they land and, once the hub's ``rsqrt(mean + eps)`` arrive, scales and adds them.

The composed mixer is two distributed RMS norms, two all-gathers and two matmuls (about 30 programs with one row)."""

from __future__ import annotations

import struct

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import gr_fold, gr_span, halfprog, row_ccl, started
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "mtp_mix"
WORKERS, BRANCHES, BANKS, TILE_ROWS = 20, 4, 8, 4
HIDDEN, LOCAL = 2560, 640
WEIGHT_TILES = 2 * TP_SIZE * WORKERS
ROWS = (1, 4)
LANE_ROWS = 8  # two users' rows: 8 x 32 tiles, on the slots and counters of the lanes' gr_span
BF16, FP32 = ttnn.bfloat16, ttnn.float32
T16, T32 = 2048, 4096
SEMAPHORES = 5
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("worker_reader", "worker_writer", "worker_compute", "hub", "hub_compute")
}
FIDELITY = {ttnn.bfloat16: ttnn.MathFidelity.HiFi4, ttnn.bfloat8_b: ttnn.MathFidelity.HiFi2}


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def groups(rows: int) -> int:
    """kernels/mtp_mix.h groups_of: 1 row: [the four branches as rows, the embedding]; more: [branch 0..3, the embedding]."""

    return 2 if rows == 1 else BRANCHES + 1


def block_weights(fc_hidden: torch.Tensor, fc_embedding: torch.Tensor) -> torch.Tensor:
    """One device's two [2560, 640] matrices in the workers' layout, ``[WORKERS x 160 x 32, 32]``: worker j's tiles are the
    80 K tiles of the hidden projection's output column j, then the embedding's; tile i is page
    ``j x 160 + (i % 20) x 8 + i // 20`` of the interleaved tensor, one contiguous run per bank."""

    tiles = torch.cat([fc_hidden, fc_embedding]).reshape(WEIGHT_TILES, 32, WORKERS, 32).permute(2, 0, 1, 3)
    run = WEIGHT_TILES // BANKS
    out = torch.zeros_like(tiles)
    for i in range(WEIGHT_TILES):
        out[:, (i % run) * BANKS + i // run] = tiles[:, i]
    return out.reshape(WORKERS * WEIGHT_TILES * 32, 32)


def _tile_rows(rows: int) -> int:
    """The height of the program's tiles for ``rows`` token rows."""

    return LANE_ROWS if rows == LANE_ROWS else TILE_ROWS


def _short_tiles(rows: torch.Tensor) -> torch.Tensor:
    """``[R, 640]`` -> ``[WORKERS, 32 R]``: each tile column as face 0's rows, then face 1's."""

    return rows.reshape(rows.shape[0], WORKERS, 2, 16).permute(1, 2, 0, 3).reshape(WORKERS, -1)


def gamma_pages(hidden: torch.Tensor, embedding: torch.Tensor, rows: int) -> torch.Tensor:
    """One device's gamma (``hidden`` [4, 640], ``embedding`` [640]) as page j = worker j's groups' tiles."""

    height = _tile_rows(rows)
    embedding = embedding.reshape(1, LOCAL).expand(height, LOCAL)
    parts = [hidden] if rows == 1 else [hidden[b : b + 1].expand(height, LOCAL) for b in range(BRANCHES)]
    return torch.cat([_short_tiles(part) for part in (*parts, embedding)], dim=1)


def _constants() -> torch.Tensor:
    tiles = torch.zeros(3, 32, 32)
    for page, ones in enumerate((32, WORKERS, 16)):
        tiles[page, 0, :ones] = 1.0
    return tiles.reshape(1, 1, 3 * 32, 32)


class Mixer:
    """The program's tensors and placement on one mesh (before any trace capture). ``weights``: :func:`block_weights` of
    every device, HIDDEN_SHARDED; ``hidden_scale`` [4, 2560] and ``embedding_scale`` [2560]: the norms' gammas."""

    def __init__(
        self, mesh, weights, hidden_scale: torch.Tensor, embedding_scale: torch.Tensor, epsilon: float
    ) -> None:
        self.forms = (*(ROWS if enabled(NAME) else ()), *((LANE_ROWS,) if gr_span.serves(mesh, LANE_ROWS) else ()))
        if enabled(NAME):
            row_ccl.prepare(mesh, TILE_ROWS)
        self.lane_span = gr_span.resources(mesh, gr_span.lane_rows()) if LANE_ROWS in self.forms else None
        self.mesh, self.weights, self.epsilon = mesh, weights, float(epsilon)
        self.line = gr_fold.line(mesh)
        self.hub = (int(row_ccl.HUB.x), int(row_ccl.HUB.y))
        self.workers = halfprog.rectangle(mesh, WORKERS, self.hub, {self.hub})
        locals_ = list(
            zip(hidden_scale.reshape(BRANCHES, HIDDEN).split(LOCAL, 1), embedding_scale.reshape(HIDDEN).split(LOCAL))
        )
        self.gamma = {
            rows: ttnn.from_torch(
                torch.stack([gamma_pages(h, e, rows) for h, e in locals_]).reshape(TP_SIZE, 1, WORKERS, -1).float(),
                dtype=FP32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            for rows in self.forms
        }
        self.constants = ttnn.from_torch(
            _constants(),
            dtype=BF16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.started = started.started_globals(mesh, (NAME, WORKERS), halfprog.core_set([self.hub]))

    def deallocate(self) -> None:
        for tensor in (*self.gamma.values(), self.constants):
            ttnn.deallocate(tensor)

    def __call__(
        self, embedding, residual, *, lanes: bool = False, single: bool = False, beside=(), valid_rows: int = 0
    ):
        """``embedding`` [1, 1, R, 640] and branch-major ``residual`` [1, 4, R, 640], bf16 tiles with R = 1 row or 32 of
        which the first four (``lanes``: eight, on the lanes' form) count -> [1, 4, R, 640] bf16 in DRAM (the rows past them
        zero; ``valid_rows`` above eight: sixteen). ``single``: only the first row counts, whatever the tile's height, and the result is a whole tile's.
        ``beside``: ``program.Part``s that run in this program."""

        height = fp.TILE if single else int(residual.shape[2])
        rows = 1 if height == 1 or single else LANE_ROWS if lanes else TILE_ROWS
        if rows not in self.forms:
            raise RuntimeError(f"{NAME} has no {rows}-row form here (forms {self.forms})")
        out = fp.allocate((1, BRANCHES, height, LOCAL), BF16, ttnn.TILE_LAYOUT, self.mesh)
        io = [*fp.join(beside)[3], embedding, residual, self.gamma[rows], self.constants, self.weights, out]
        fp.run_program(io, self._program(embedding, residual, out, rows, beside))
        if lanes and valid_rows > LANE_ROWS:
            fp.run_program(io, self._program(embedding, residual, out, rows, first=LANE_ROWS))
        fp.stamp_parts(beside)
        fp.stamp_topology(out, residual, shard_dim=3)
        return out

    def _program(self, embedding, residual, out, rows: int, beside=(), first: int = 0):
        mesh, line = self.mesh, self.line
        noc = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))
        n, dtype, tile_rows = groups(rows), self.weights.dtype, _tile_rows(rows)
        s16, s32 = tile_rows * 64, tile_rows * 128
        sized = [("MTP_MIX_TILE_ROWS", str(tile_rows))]
        weight_tile = fp.TILE_BYTES[dtype]
        workers, hub = halfprog.core_set(self.workers), halfprog.core_set([self.hub])
        both = halfprog.core_set([*self.workers, self.hub])
        state = self.lane_span.slots if rows == LANE_ROWS else row_ccl._family(mesh, NAME, TILE_ROWS)
        stride = row_ccl.slot_stride(state.rows_max)
        hub_noc, hub_core = noc(self.hub), ttnn.CoreCoord(*self.hub)
        short = lambda i, dtype_, pages: fp.cb_descriptor(
            i, dtype_, s16 if dtype_ == BF16 else s32, pages, both if i < 3 else workers, tile_rows
        )
        cbs = [
            short(0, BF16, n * TP_SIZE * WORKERS + 1),  # the last page: the sums behind the last device's slice
            fp.cb_descriptor(1, FP32, 64, 1, both),
            fp.cb_descriptor(2, FP32, T32, 1, both),
            fp.cb_descriptor(3, dtype, weight_tile, WEIGHT_TILES, workers),
            short(4, FP32, n),
            short(5, BF16, n),
            fp.cb_descriptor(6, BF16, T16, 1, workers),
            short(7, FP32, 2),
            short(8, FP32, 2),
            short(9, BF16, n),
            short(10, FP32, n),
            short(11, FP32, 2),
            short(12, BF16, n - 1),
            fp.cb_descriptor(13, BF16, 1024 + 64 + 1024, 1, workers),
            fp.cb_descriptor(3, BF16, T16, 2, hub),
            fp.cb_descriptor(4, FP32, T32, 1, hub),
            fp.cb_descriptor(5, FP32, T32, 2, hub),
            fp.cb_descriptor(6, FP32, T32, 2, hub),
        ]
        semaphores = [fp.semaphore_descriptor(i, both) for i in range(SEMAPHORES)]
        more, more_cbs, more_semaphores, _ = fp.join(beside, [*self.workers, self.hub])
        inputs = (embedding, residual, self.gamma[rows], self.constants, self.weights)
        reader_ct = [rows, weight_tile] + [a for t in inputs for a in fp.accessor_args(t)]
        reader_rt = [
            (
                ttnn.CoreCoord(*c),
                [j, *(t.buffer_address() for t in inputs), hub_noc.x, hub_noc.y, self.started[0], first],
            )
            for j, c in enumerate(self.workers)
        ]
        shared = [
            fp.reader_kernel(KERNELS["worker_reader"], workers, reader_ct, reader_rt, defines=sized),
            fp.compute_kernel(
                KERNELS["worker_compute"], workers, [rows], fidelity=FIDELITY[dtype], fp32_dest=True, defines=sized
            ),
            fp.compute_kernel(
                KERNELS["hub_compute"],
                hub,
                [_bits(1.0 / (BRANCHES * HIDDEN)), _bits(1.0 / HIDDEN), _bits(self.epsilon)],
                fp32_dest=True,
                defines=sized,
            ),
        ]
        corner, last = noc(self.workers[0]), noc(self.workers[-1])
        rect = [corner.x, corner.y, last.x, last.y, WORKERS]
        hub_ct = [rows, *fp.accessor_args(self.constants)]

        def kernels(rank, backward, forward):
            writer_rt = [
                (ttnn.CoreCoord(*c), [j, out.buffer_address(), hub_noc.x, hub_noc.y, rank, first])
                for j, c in enumerate(self.workers)
            ]
            hub_rt = [rank, self.constants.buffer_address(), state.slots_addr, stride, *state.data_addr]
            hub_rt += [state.seq_addr, *self.started, *rect]
            return (
                shared
                + more
                + [
                    fp.writer_kernel(
                        KERNELS["worker_writer"], workers, [rows, *fp.accessor_args(out)], writer_rt, defines=sized
                    ),
                    fp.reader_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + backward)], defines=sized),
                    fp.writer_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + forward)], defines=sized),
                ]
            )

        return row_ccl.line_program(mesh, line, kernels, cbs + more_cbs, semaphores + more_semaphores, hub_core)


def serves(mesh, dtype) -> bool:
    """Whether the MTP input mixer runs here: switched on, the TP=4 line, eight banks, a weight format with a fidelity."""

    return (
        (enabled(NAME) or gr_span.lanes_wanted())
        and TP_SIZE == 4
        and dtype in FIDELITY
        and isinstance(mesh, ttnn.MeshDevice)
        and tuple(int(v) for v in mesh.shape) == (1, TP_SIZE)
        and int(mesh.dram_grid_size().x) == BANKS
    )


def admits(mixer, height: int, valid_rows: int | None, lanes: bool = False) -> bool:
    """Whether ``mixer`` (or None) has a form for ``valid_rows`` rows of a tile of ``height`` rows; ``lanes``: the lanes
    pass's, whose exchange slots exist inside that pass only (``transient_l1``): no other caller may take it."""

    if mixer is None:
        return False
    if height == 1:
        return 1 in mixer.forms
    if height != fp.TILE or valid_rows is None:
        return False
    return (
        LANE_ROWS in mixer.forms and valid_rows <= mixer.lane_span.rows
        if lanes
        else valid_rows == TILE_ROWS and TILE_ROWS in mixer.forms
    )


def composed(mixer, embedding, residual):
    return mixer.composed(embedding, residual)


register(
    FusedKernel(
        name=NAME,
        replaces="the MTP input mixer's two distributed RMS norms, two all-gathers and two projections",
        tolerance=COMPONENT,
        fused=Mixer.__call__,
        composed=composed,
        component_proof="tests/test_mtp_mix_device.py against the float reference, beside the composed mixer's error",
    )
)

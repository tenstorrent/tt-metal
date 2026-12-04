# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Block weights from reduced Q and K, the score phase of the block-sparse pre-pass, as one ``ttnn.generic_op``.

A cell is 16 tokens; ``block_scoring_reference`` defines the two reductions and the weights. Per device, on an SP
ring of ``S`` devices with ``rows`` tokens each (``pc = rows / 16`` cells, ``pc_pad`` = ``pc`` rounded up to 32):

* in: reduced Q ``[1, H, pc_pad, C]`` (this device's cells) and the gathered reduced K ``[1, H, S * pc_pad, C]`` (shard
  ``s`` at rows ``[s * pc_pad, (s + 1) * pc_pad)``), bf16. ``C`` is the head dim (``subblock``: cell means) or 8 times
  it (``dba``: folded cells).
* out: ``weights [1, H, nb_pad, S * nb_pad]`` fp32, persistent and rewritten in place by every call: row = local query
  block, column ``s * nb_pad + v`` = key block ``v`` of shard ``s``; pad rows and columns are 0.

``subblock`` (blocks of 4 cells): ``weights[u, v] = f_u * sum exp(S[m, n] / sqrt(D))`` over the cell pairs of the
block pair, ``S`` the cell score matrix and ``f_u > 0`` one factor per row: the row order and proportions of the
reference's log-sum-exp scores.

``dba`` (blocks of 8 cells): ``weights[u, v]`` = the sum over the cell pairs of the block pair of
``softmax(S / (2 * 16 * sqrt(D)))``, the softmax of a query cell taken over the real key cells of all shards: a row
sums to the number of real cells of its query block.

The kernels (``kernels/block_cell_score``) keep each core's reduced-Q tile rows resident and stream the head's reduced
K once; the cores of a head split its Q tile rows. ``update`` writes the request's real cell counts into a buffer whose
shape depends only on the constructor arguments, in place when traced, so one capture replays for every request.

Exact matmuls. A matmul on the matrix engine rounds every product to 10 fractional bits of the largest exponent among
the 8 products it shares a lane with. For the cell scores the error grows with ``|q| |k|`` and ``exp`` turns it into
a relative error of the weights (``subblock``: 2.7e-3 of a row's largest weight at token norms of 21, 1e-2 to 1.5e-2
at 31; ``dba``, 13696 rows: 2.7e-3 at 31); for the sums of cells into blocks it grows with the spread of the summed
exponentials. With ``exact_matmuls`` every matmul has one product per lane: a Q tile is multiplied as 8 planes, a
selector as its ``block_cells`` parts, and the results add up in fp32, so the scores are fp32 sums of exact products
and the weights carry only the 11-bit read of the summed terms (about 1e-3). The price is 8 times the score matmuls
and, where 8 planes of a core's Q rows do not fit L1 with its sums, several passes over K. It is the default for
``subblock`` at HiFi4. ``dba`` keeps the plain matmuls unless asked: its Q rows are 8 times larger, so the exact
program is many times slower than the plain one.

Inputs. The reader fetches 2048 B bf16 tile pages by tile index, so ``q`` and ``k`` must be bf16 tensors in tile
layout in interleaved DRAM, of the shapes above: a call with anything else (bf8, row-major, L1) raises ``ValueError``
instead of reading other bytes as bf16 tiles.

Construct before any trace is captured. The constant tiles and ``weights`` are allocated by the constructor (the pad
rows and columns of ``weights`` are written only there) and the request buffer by the first ``update``. A captured
trace writes, at every replay, to the addresses its capture used, and a buffer allocated after that capture can lie
on them: one replay of the earlier trace then changes the constants and the weights on every device, and the next
call returns wrong weights with no error. So the instance is constructed, and ``update`` called once, before the first
trace is captured on its mesh device (or after every earlier trace was released). Nothing here can check it;
``BlockCellPrepass`` does at its construction.
"""

from __future__ import annotations

import math
import os
import struct
from collections.abc import Sequence

import torch

import ttnn

from ..utils.tensor import from_torch
from ..utils.tracing import StateTensor
from .block_scoring_reference import DBA, SUBBLOCK

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "block_cell_score")
TILE = 32
CELL = 16
BLOCK_CELLS = {SUBBLOCK: 4, DBA: 8}
TILE_BYTES_BF16 = 2048
TILE_BYTES_FP32 = 4096
SENTINEL = -(2.0**126)
META_WORDS = 16
META_SHARDS = 8
MAX_ROWS = 4
# Inner positions the matrix engine sums in one lane: the planes of a Q tile with exact matmuls.
LANE = 8
N_FIXED_CONSTS = 2
L1_CB_BUDGET = 1_300_000
# exp(GROWTH_LIMIT) bounds every exponential of a row against its reference; past it the reference is raised.
GROWTH_LIMIT = 32 * math.log(2.0)
# The largest growth limit the constructor takes, in nats. fp32 ends at exp(88.7): an exponential beyond it is inf
# before any reference is raised, and the weights of its row are inf or NaN. A row's sums add up to S * cells_pad
# exponentials (9 nats more at 13696 rows), so the limit stays 24 nats under the end.
MAX_GROWTH_LIMIT = 64.0
CB_Q, CB_K, CB_CONST, CB_BIAS, CB_META, CB_META_W, CB_P, CB_E, CB_REF = range(9)
CB_FLAG, CB_REF_NEW, CB_ALPHA, CB_STAT, CB_FAC, CB_F, CB_EF, CB_W, CB_PART, CB_Z = range(9, 19)


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


def _require_bf16_tiles(name: str, x: ttnn.Tensor, shape: tuple[int, ...]) -> None:
    """Raise unless ``x`` is what the reader fetches: bf16 tiles of ``shape`` in interleaved DRAM."""
    memory = x.memory_config()
    if (
        tuple(x.shape) != shape
        or x.dtype != ttnn.bfloat16
        or x.layout != ttnn.TILE_LAYOUT
        or memory.buffer_type != ttnn.BufferType.DRAM
        or memory.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError(
            f"{name} must be a bf16 tile-layout tensor of shape {shape} in interleaved DRAM, got {tuple(x.shape)}, "
            f"{x.dtype}, {x.layout}, {memory}"
        )


def score_scale(mode: str, head_dim: int) -> float:
    """What multiplies a cell score before the exponential."""
    return 1.0 / math.sqrt(head_dim) if mode == SUBBLOCK else 1.0 / (2 * CELL * math.sqrt(head_dim))


class BlockCellScore:
    """Block weights for one shape (mode, local heads, head dim, local rows, SP factor). ``math_fidelity`` is the
    score matmul's; the selector matmuls that sum cells into blocks run at HiFi4. ``growth_limit`` (nats) is how far a
    scaled score may pass its row's reference before the reference is raised, in (0, MAX_GROWTH_LIMIT]: the
    constructor raises ``ValueError`` on any other value. ``exact_matmuls``: one product per lane in every matmul
    (HiFi4 only); ``None`` picks it for ``subblock`` at HiFi4.

    Construct it, and call ``update`` once, before any trace is captured on ``mesh_device`` (module docstring)."""

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        sp_axis: int,
        num_heads: int,
        head_dim: int,
        rows: int,
        mode: str,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        growth_limit: float = GROWTH_LIMIT,
        exact_matmuls: bool | None = None,
    ) -> None:
        assert mode in BLOCK_CELLS, mode
        assert rows % CELL == 0 and head_dim % TILE == 0, (rows, head_dim)
        # Before any buffer is allocated. A NaN fails the comparison too.
        if not 0.0 < growth_limit <= MAX_GROWTH_LIMIT:
            raise ValueError(
                f"growth_limit must be in (0, {MAX_GROWTH_LIMIT}] nats, got {growth_limit}: a row's exponentials "
                "reach exp(growth_limit) before its reference is raised, and fp32 ends at exp(88.7)"
            )
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.sp_factor = tuple(mesh_device.shape)[sp_axis]
        assert self.sp_factor <= META_WORDS - META_SHARDS, self.sp_factor
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.mode = mode
        self.math_fidelity = math_fidelity
        self.growth_limit = growth_limit
        if exact_matmuls is None:
            exact_matmuls = mode == SUBBLOCK and math_fidelity == ttnn.MathFidelity.HiFi4
        assert not exact_matmuls or math_fidelity == ttnn.MathFidelity.HiFi4, "an exact product needs all four phases"
        self.exact_matmuls = exact_matmuls
        self.q_planes = LANE if exact_matmuls else 1
        self.block_cells = BLOCK_CELLS[mode]
        self.cell_dim = head_dim if mode == SUBBLOCK else head_dim * (CELL // 2)
        self.cells = rows // CELL
        self.cells_pad = _round_up(self.cells, TILE)
        self.nb = -(-self.cells // self.block_cells)
        self.nb_pad = _round_up(self.nb, TILE)
        self.scale = score_scale(mode, head_dim)
        self.softmax = mode == DBA
        # K column tiles per step: one DBA column tile is as many tiles as a whole SubBlock group.
        self.step_tiles = 1 if mode == DBA else self.block_cells
        # Parts of a selector and of the all-ones tile: one product per lane in their matmuls.
        self.selector_parts = self.block_cells if exact_matmuls else 1
        self.ones_parts = LANE if exact_matmuls else 1
        self.n_consts = N_FIXED_CONSTS + self.block_cells * self.selector_parts + int(self.softmax) * self.ones_parts
        # The cores of a head split its Q tile rows; a core holds at most resident_rows of them.
        grid = mesh_device.compute_with_storage_grid_size()
        self.grid_x = grid.x
        self.cores_per_head = min(grid.x * grid.y // num_heads, self.cells_pad // TILE)
        assert self.cores_per_head >= 1, (grid.x, grid.y, num_heads)
        self.resident_rows = -(-(self.cells_pad // TILE) // self.cores_per_head)
        assert self.resident_rows <= MAX_ROWS, (self.cells_pad, self.cores_per_head)
        # A core whose rows do not fit L1 together runs them in equal passes of at most pass_rows, each with its own
        # K stream.
        fits = [rows for rows in range(1, self.resident_rows + 1) if self.cb_bytes(rows) <= L1_CB_BUDGET]
        if not fits:
            raise ValueError(f"block_cell_score circular buffers need {self.cb_bytes(1)} B of L1 per Q tile row")
        self.pass_rows = fits[-1]

        g, parts = self.block_cells, self.selector_parts
        consts = torch.zeros(self.n_consts, TILE, TILE)
        consts[1] = SENTINEL
        cell = torch.arange(TILE)
        # Selector i sums the g cells of a block into column i * 32 / g + block: tile i of a group on the key side,
        # selector 0 on the (transposed) query side. Its part a holds the cell a of every block (all cells when it is
        # the only part). The softmax's row sums come from an all-ones tile, whose part j holds the rows j modulo 8.
        for i in range(g):
            for a in range(parts):
                pick = cell[cell % parts == a]
                consts[N_FIXED_CONSTS + i * parts + a, pick, i * (TILE // g) + pick // g] = 1.0
        if self.softmax:
            for j in range(self.ones_parts):
                consts[N_FIXED_CONSTS + g * parts + j, cell[cell % self.ones_parts == j]] = 1.0
        self.consts = from_torch(
            consts.reshape(1, 1, self.n_consts * TILE, TILE), device=mesh_device, dtype=ttnn.bfloat16
        )
        self.weights = from_torch(
            torch.zeros(1, num_heads, self.nb_pad, self.sp_factor * self.nb_pad),
            device=mesh_device,
            dtype=ttnn.float32,
        )
        self.cell_counts = StateTensor()
        self._program: ttnn.MeshProgramDescriptor | None = None

    # ------------------------------------------------------------------ per-request data

    def update(self, real_cells: Sequence[int], *, traced: bool) -> None:
        """Write one request's real cells per shard (a prefix of each shard) into the persistent buffer (in place
        when ``traced``)."""
        S = self.sp_factor
        assert len(real_cells) == S and all(0 <= n <= self.cells for n in real_cells), (real_cells, self.cells)
        meta = torch.zeros(S, 1, 1, META_WORDS, dtype=torch.int32)
        meta[:, 0, 0, 0] = torch.tensor(real_cells, dtype=torch.int32)
        meta[:, 0, 0, META_SHARDS : META_SHARDS + S] = torch.tensor(real_cells, dtype=torch.int32)
        self.cell_counts.update(
            from_torch(
                meta,
                device=self.mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_axes=[self.sp_axis, None, None, None],
            ),
            traced=traced,
        )

    # ------------------------------------------------------------------ program

    def cb_bytes(self, resident_rows: int) -> int:
        """Circular-buffer bytes of a core that holds ``resident_rows`` Q tile rows in one pass."""
        return sum(pages * page for _, pages, page, _ in self._cb_sizes(resident_rows))

    def passes(self, rows: int) -> int:
        """Passes of a core over its ``rows`` Q tile rows: the fewest equal shares of at most ``pass_rows`` (the
        kernels' ``pass_count``)."""
        return next(p for p in range(1, rows + 1) if rows % p == 0 and rows // p <= self.pass_rows)

    def _cb_sizes(self, nq: int) -> list[tuple[int, int, int, object]]:
        """(index, pages, page bytes, dtype) of every circular buffer of a core with ``nq`` Q tile rows per pass."""
        ks, ct = self.step_tiles, self.cell_dim // TILE
        nbgt = self.sp_factor * self.nb_pad // TILE
        bf16, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
        sizes = [
            (CB_Q, nq * ct * self.q_planes, TILE_BYTES_BF16, bf16),
            (CB_K, 2 * ks * ct, TILE_BYTES_BF16, bf16),
            (CB_CONST, self.n_consts, TILE_BYTES_BF16, bf16),
            (CB_BIAS, 2, TILE_BYTES_FP32, f32),
            (CB_META, 1, META_WORDS * 4, u32),
            (CB_P, nq * ks, TILE_BYTES_FP32, f32),
            (CB_E, nq * nbgt, TILE_BYTES_FP32, f32),
            (CB_REF, nq, TILE_BYTES_FP32, f32),
            (CB_FLAG, 1, TILE_BYTES_FP32, f32),
            (CB_REF_NEW, 1, TILE_BYTES_FP32, f32),
            (CB_ALPHA, 1, TILE_BYTES_FP32, f32),
            (CB_F, nq, TILE_BYTES_FP32, f32),
            (CB_EF, nq, TILE_BYTES_FP32, f32),
            (CB_W, 2 * nq, TILE_BYTES_FP32, f32),
        ]
        if self.softmax:
            # The open tile of a group between its steps, and the row sums.
            return sizes + [(CB_PART, nq, TILE_BYTES_FP32, f32), (CB_Z, nq, TILE_BYTES_FP32, f32)]
        # The references' round trip through the writer.
        return sizes + [
            (CB_META_W, 1, META_WORDS * 4, u32),
            (CB_STAT, nq, TILE_BYTES_FP32, f32),
            (CB_FAC, nq, TILE_BYTES_FP32, f32),
        ]

    def _build(self, q: ttnn.Tensor, k: ttnn.Tensor) -> ttnn.MeshProgramDescriptor:
        H, S, g = self.num_heads, self.sp_factor, self.block_cells
        qt, ct, nbpt = self.cells_pad // TILE, self.cell_dim // TILE, self.nb_pad // TILE
        nx, cph = self.grid_x, self.cores_per_head
        # Core ci (row-major) serves head ci // cph and Q tile rows [k qt // cph, (k + 1) qt // cph), k = ci % cph.
        by_rows: dict[int, list[ttnn.CoreRange]] = {}
        for ci in range(H * cph):
            k_core = ci % cph
            nq = (k_core + 1) * qt // cph - k_core * qt // cph
            core = ttnn.CoreCoord(ci % nx, ci // nx)
            by_rows.setdefault(nq, []).append(ttnn.CoreRange(core, core))
        cores = ttnn.CoreRangeSet([r for ranges in by_rows.values() for r in ranges])

        cbs = []
        for nq, ranges in by_rows.items():
            group = ttnn.CoreRangeSet(ranges)
            for idx, pages, page, dtype in self._cb_sizes(nq // self.passes(nq)):
                fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)
                cbs.append(ttnn.CBDescriptor(total_size=pages * page, core_ranges=group, format_descriptors=[fmt]))

        named = [
            ("q_tile_rows", qt),
            ("dim_tiles", ct),
            ("block_cells", g),
            ("block_tiles", nbpt),
            ("cores_per_head", cph),
            ("grid_x", nx),
            ("num_shards", S),
            ("step_tiles", self.step_tiles),
            ("softmax", int(self.softmax)),
            ("score_fidelity", int(self.math_fidelity.value)),
            ("exact_matmuls", int(self.exact_matmuls)),
            ("pass_rows", self.pass_rows),
            ("scale_bits", _f32_bits(self.scale)),
            ("grow_bits", _f32_bits(self.growth_limit / self.scale)),
        ]
        counts = self.cell_counts.value
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        # Exact fp32 copies of the sums, references and factors.
        exact = {CB_BIAS, CB_E, CB_REF, CB_REF_NEW, CB_ALPHA, CB_FAC, CB_F, CB_PART, CB_Z}
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i, *_ in self._cb_sizes(1):
            if i in exact:
                modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes

        def kernel(name: str, tensors: list[ttnn.Tensor], kernel_config) -> ttnn.KernelDescriptor:
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KERNEL_DIR, name),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
                named_compile_time_args=named,
                common_runtime_args=[0] * len(tensors),
                config=kernel_config,
            )

        prog = ttnn.ProgramDescriptor(
            kernels=[
                kernel("block_cell_score_reader.cpp", [q, k, self.consts, counts], ttnn.ReaderConfigDescriptor()),
                kernel("block_cell_score_writer.cpp", [self.weights, counts], ttnn.WriterConfigDescriptor()),
                kernel("block_cell_score_compute.cpp", [], config),
            ],
            semaphores=[],
            cbs=cbs,
        )
        prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
        mesh_rows, mesh_cols = tuple(self.mesh_device.shape)
        last = ttnn.MeshCoordinate(mesh_rows - 1, mesh_cols - 1)
        mesh = ttnn.MeshProgramDescriptor()
        mesh[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), last)] = prog
        return mesh

    # ------------------------------------------------------------------ forward

    def __call__(self, q: ttnn.Tensor, k: ttnn.Tensor) -> ttnn.Tensor:
        """``weights`` for reduced ``q [1, H, pc_pad, C]`` and gathered reduced ``k [1, H, S * pc_pad, C]``, both bf16
        tiles in interleaved DRAM (``ValueError`` otherwise). The returned tensor is this instance's persistent
        buffer."""
        H, S = self.num_heads, self.sp_factor
        _require_bf16_tiles("reduced q", q, (1, H, self.cells_pad, self.cell_dim))
        _require_bf16_tiles("reduced k", k, (1, H, S * self.cells_pad, self.cell_dim))
        counts = self.cell_counts.value
        assert counts is not None, "update() sets the real cell counts first"
        if self._program is None:
            self._program = self._build(q, k)
        for _, prog in self._program:
            prog.kernels[0].common_runtime_args = [t.buffer_address() for t in (q, k, self.consts, counts)]
            prog.kernels[1].common_runtime_args = [self.weights.buffer_address(), counts.buffer_address()]
        ttnn.generic_op([q, k, self.consts, counts, self.weights], self._program)
        return self.weights

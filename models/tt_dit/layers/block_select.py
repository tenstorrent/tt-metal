# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Block selection for block-sparse ring attention, as one ``ttnn.generic_op`` program.

Per device of an SP ring of ``S`` devices, turns block weights ``W [1, H, nb_pad, S * nb_pad]`` (fp32, tile layout)
into the uint32 block mask ``[1, H, nb_pad64, S * nb_pad64]`` that ``ttnn.transformer.sparse_ring_sdpa`` reads with
block size 64. Row ``u`` of ``W`` is local query block ``u``, column ``s * nb_pad + v`` key block ``v`` of shard ``s``;
blocks are ``block_size`` tokens (64 or 128), ``nb_pad = round_up(ceil(rows / block_size), 32)`` and ``nb_pad64`` the
same for 64. Weights are not negative, and the padding rows and columns of ``W`` are zero.

Per query block, over the real key blocks (``kernels/block_select/block_select_*.cpp``):

* ``top_k``: keeps every block whose weight reaches the k-th largest weight of the row.
* ``top_p``: with the row's weights in descending order, the threshold is the weight at the first position whose
  running fp32 sum reaches ``tau`` times the row total, the last of those running sums; keeps every block whose weight
  reaches the threshold.

Blocks tied with the threshold are all kept. With ``block_size`` 128 a kept block becomes its 2 x 2 blocks of 64,
limited to the real ones. Padding rows and columns of the mask are zero. fp32 weights below 2**-126 compare as zero.

``update`` writes a request (``tau`` or ``k``, the real blocks per shard) into buffers whose shapes depend only on the
constructor arguments and that are allocated at construction, in place, so one program and one captured trace serve
every request.

The sort holds the ``k_max`` largest weights of a row; by default every block, which top-p needs for a row whose
weights are nearly equal. With a smaller ``k_max`` the top-p row total is the fp32 sum in column order, and a row
that does not reach its target within the sort keeps its ``k_max`` largest weights.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import torch

import ttnn

from ..utils.tensor import from_torch

KERNEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "block_select")
TILE = 32
MASK_BLOCK = 64
TILE_BYTES_BF16 = 2048
TILE_BYTES_FP32 = 4096
# Below every weight, a power of two, so it is exact in bf16 and fp32.
SENTINEL = -(2.0**126)
MASK_PAGE_TILES = 8
REQUEST_WORDS = 16
L1_CB_BUDGET = 1_300_000
TOP_K = "top_k"
TOP_P = "top_p"


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _round_up(value: int, multiple: int) -> int:
    return -(-value // multiple) * multiple


@dataclass(frozen=True)
class SelectRequest:
    """One request. ``key_blocks[s]``: real 64-token blocks of shard ``s``, the first blocks of the shard.
    ``query_blocks[s]``: real 64-token query blocks of the devices at ring position ``s`` (None: ``key_blocks``).
    ``tau`` in (0, 1] for top-p, ``k`` for top-k."""

    key_blocks: tuple[int, ...]
    tau: float | None = None
    k: int | None = None
    query_blocks: tuple[int, ...] | None = None


class BlockSelect:
    """Block selection for one shape (local heads, local rows, SP factor, block size, rule, ``k_max``).

    ``k_max``: the row's largest weights the sort holds, rounded up to 32. None: every block. Top-k needs
    ``k <= k_max``.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        sp_axis: int,
        num_heads: int,
        rows: int,
        block_size: int,
        mode: str,
        k_max: int | None = None,
    ) -> None:
        assert rows % TILE == 0 and block_size in (MASK_BLOCK, 2 * MASK_BLOCK), (rows, block_size)
        assert mode in (TOP_K, TOP_P), mode
        self.mesh_device = mesh_device
        self.sp_axis = sp_axis
        self.sp_factor = tuple(mesh_device.shape)[sp_axis]
        assert 2 + self.sp_factor <= REQUEST_WORDS, self.sp_factor
        self.num_heads = num_heads
        self.rows = rows
        self.block_size = block_size
        self.factor = block_size // MASK_BLOCK
        self.mode = mode
        self.nb = -(-rows // block_size)
        self.nb_pad = _round_up(self.nb, TILE)
        self.nb64 = -(-rows // MASK_BLOCK)
        self.nb_pad64 = _round_up(self.nb64, TILE)
        n_blocks = self.sp_factor * self.nb
        self.k_max = n_blocks if k_max is None else k_max
        assert 1 <= self.k_max <= n_blocks, (k_max, n_blocks)
        self.kt = -(-self.k_max // TILE)
        self.capped = mode == TOP_P and self.kt * TILE < n_blocks
        self.n_selectors = 2 + self.factor + self.sp_factor

        # Allocated here, before any trace can be captured: a replay writes to its capture-time addresses, and a
        # buffer allocated after the capture can land on them.
        self._request_spec = dict(
            device=mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=[sp_axis, None, None, None]
        )
        self._selectors_spec = dict(
            device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_axes=[None, None, None, None]
        )
        words = torch.zeros(self.sp_factor, 1, 1, REQUEST_WORDS, dtype=torch.int32)
        self._request = from_torch(words, **self._request_spec)
        self._selectors = from_torch(torch.zeros(1, 1, self.n_selectors * TILE, TILE), **self._selectors_spec)
        self._has_request = False
        self._program: ttnn.MeshProgramDescriptor | None = None

    # ------------------------------------------------------------------ per-request buffers

    def update(self, request: SelectRequest) -> None:
        """Write one request into the persistent buffers, in place."""
        S, F = self.sp_factor, self.factor
        key = [int(n) for n in request.key_blocks]
        query = key if request.query_blocks is None else [int(n) for n in request.query_blocks]
        assert len(key) == S and len(query) == S, (key, query, S)
        assert all(0 <= n <= self.nb64 for n in key + query), (key, query, self.nb64)
        real = sum(-(-n // F) for n in key)
        if self.mode == TOP_K:
            assert request.tau is None and 1 <= request.k <= min(self.k_max, real), (request.k, self.k_max, real)
            value = request.k - 1
        else:
            assert request.k is None and 0.0 < request.tau <= 1.0, request.tau
            value = _f32_bits(request.tau)

        words = torch.zeros(S, 1, 1, REQUEST_WORDS, dtype=torch.int32)
        words[..., 0] = value
        words[:, 0, 0, 1] = torch.tensor(query, dtype=torch.int32)
        words[..., 2 : 2 + S] = torch.tensor(key, dtype=torch.int32)

        # zero, SENTINEL, the F full-tile selectors (m @ selector doubles the columns of half a 128-token tile, or
        # copies a 64-token tile), then per shard the selector of the mask tile its real blocks end in.
        selectors = torch.zeros(self.n_selectors, TILE, TILE)
        selectors[1] = SENTINEL
        v = torch.arange(TILE // F)
        for f in range(F):
            for d in range(F):
                selectors[2 + f, f * (TILE // F) + v, F * v + d] = 1.0
        for s, n in enumerate(key):
            tile, real_columns = divmod(n, TILE)
            if real_columns:
                selectors[2 + F + s] = selectors[2 + tile % F]
                selectors[2 + F + s, :, real_columns:] = 0.0

        selectors = selectors.reshape(1, 1, self.n_selectors * TILE, TILE)
        ttnn.copy_host_to_device_tensor(from_torch(words, on_host=True, **self._request_spec), self._request)
        ttnn.copy_host_to_device_tensor(from_torch(selectors, on_host=True, **self._selectors_spec), self._selectors)
        self._has_request = True

    # ------------------------------------------------------------------ program

    @staticmethod
    def _cb(idx: int, pages: int, cores, page_size: int, dtype) -> ttnn.CBDescriptor:
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)
        return ttnn.CBDescriptor(total_size=pages * page_size, core_ranges=cores, format_descriptors=[fmt])

    def _build(self, weights: ttnn.Tensor, mask: ttnn.Tensor) -> ttnn.MeshProgramDescriptor:
        """One program for every device: the request and the weights differ per device, the program does not."""
        H, S, F, KT = self.num_heads, self.sp_factor, self.factor, self.kt
        NBPT, NBPT64 = self.nb_pad // TILE, self.nb_pad64 // TILE
        NBGT, NBGT64 = S * NBPT, S * NBPT64
        MC = min(MASK_PAGE_TILES, NBGT64)
        assert NBGT64 % MC == 0 and KT <= NBGT, (NBGT64, KT, NBGT)
        top_p = self.mode == TOP_P
        grid = self.mesh_device.compute_with_storage_grid_size()
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        named = [
            ("NBPT", NBPT),
            ("NBGT", NBGT),
            ("NBPT64", NBPT64),
            ("NBGT64", NBGT64),
            ("F", F),
            ("KT", KT),
            ("MC", MC),
            ("NX", grid.x),
            ("UNITS", H * NBPT),
            ("NCORES", grid.x * grid.y),
            ("TOP_P", int(top_p)),
            ("CAPPED", int(self.capped)),
            ("N_SEL", self.n_selectors),
        ]

        bf16, f32, u32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
        # 0 weights, 1 selectors, 19 sorted tiles, 20 threshold, 24 the 0 / 1 tiles, 25 sort buffer, 26 loser;
        # top-p: 21 running sums, 22 target.
        tiles = [(0, NBGT, f32), (1, self.n_selectors, bf16), (19, KT, f32), (20, 1, f32)]
        tiles += [(24, NBGT, bf16), (25, KT, f32), (26, 1, f32)]
        if top_p:
            tiles += [(21, KT, f32), (22, 1, f32)]
        row_bytes = MC * TILE * 4
        # 2, 3 the request page of compute and of the writer, 4 a zero mask row, 16 mask pages.
        raw = [(2, 1, REQUEST_WORDS * 4), (3, 1, REQUEST_WORDS * 4), (4, 1, row_bytes), (16, 2, TILE * row_bytes)]
        total = sum(n * (TILE_BYTES_FP32 if dt == f32 else TILE_BYTES_BF16) for _, n, dt in tiles)
        total += sum(n * size for _, n, size in raw)
        if total > L1_CB_BUDGET:
            raise ValueError(f"block_select circular buffers need {total} B of L1 (> {L1_CB_BUDGET})")
        cbs = [self._cb(i, n, cores, TILE_BYTES_FP32 if dt == f32 else TILE_BYTES_BF16, dt) for i, n, dt in tiles]
        cbs += [self._cb(i, n, cores, size, u32) for i, n, size in raw]

        # The 0 / 1 tiles times a 0 / 1 selector are exact at any fidelity.
        config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=True,
        )
        # Exact fp32 copies and transposes for every tile the selection reads.
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for i in (0, 20, 25, 26):
            modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        config.unpack_to_dest_mode = modes

        def kernel(name: str, tensors: list[ttnn.Tensor], kernel_config) -> ttnn.KernelDescriptor:
            return ttnn.KernelDescriptor(
                kernel_source=os.path.join(KERNEL_DIR, name),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cores,
                compile_time_args=[a for t in tensors for a in ttnn.TensorAccessorArgs(t).get_compile_time_args()],
                named_compile_time_args=named,
                runtime_args=[],
                common_runtime_args=[0] * len(tensors),
                config=kernel_config,
            )

        prog = ttnn.ProgramDescriptor(
            kernels=[
                kernel(
                    "block_select_reader.cpp", [weights, self._request, self._selectors], ttnn.ReaderConfigDescriptor()
                ),
                kernel("block_select_writer.cpp", [mask, self._request], ttnn.WriterConfigDescriptor()),
                kernel("block_select_compute.cpp", [], config),
            ],
            semaphores=[],
            cbs=cbs,
        )
        prog.custom_program_hash = ttnn.compute_program_descriptor_hash(prog)
        rows, cols = tuple(self.mesh_device.shape)
        mesh = ttnn.MeshProgramDescriptor()
        mesh[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(rows - 1, cols - 1))] = prog
        return mesh

    # ------------------------------------------------------------------ forward

    def __call__(self, weights: ttnn.Tensor) -> ttnn.Tensor:
        """``block_mask`` uint32 [1, H, nb_pad64, S * nb_pad64] for ``weights`` fp32 [1, H, nb_pad, S * nb_pad]. The
        caller owns and deallocates it."""
        H, S = self.num_heads, self.sp_factor
        assert tuple(weights.shape) == (1, H, self.nb_pad, S * self.nb_pad), (weights.shape, self.nb_pad)
        assert weights.dtype == ttnn.float32 and self._has_request, "fp32 weights, after update()"
        # The reader fetches 4096 B tile pages by tile index: any other layout or memory gives a wrong mask.
        memory = weights.memory_config()
        if (
            weights.layout != ttnn.TILE_LAYOUT
            or memory.buffer_type != ttnn.BufferType.DRAM
            or memory.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
        ):
            raise ValueError(f"weights must be a tile-layout tensor in interleaved DRAM: {weights.layout}, {memory}")
        mask = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, H, self.nb_pad64, S * self.nb_pad64]),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
            self.mesh_device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        if self._program is None:
            self._program = self._build(weights, mask)
        request, selectors = self._request.buffer_address(), self._selectors.buffer_address()
        for _, prog in self._program:
            prog.kernels[0].common_runtime_args = [weights.buffer_address(), request, selectors]
            prog.kernels[1].common_runtime_args = [mask.buffer_address(), request]
        ttnn.generic_op([weights, self._request, self._selectors, mask], self._program)
        return mask

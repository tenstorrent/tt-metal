# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill rotations for still images.

Media tokens occupy consecutive physical KV rows. Their logical coordinates
share a time index and advance across the merged patch grid. The following
text resumes after the larger grid dimension.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import chunk_start_rows
from models.demos.deepseek_v3_d_p.tt.mla.rope import RotarySetup, cos_sin_from_angles


@dataclass(frozen=True)
class MediaGrid:
    """First physical media token and post-merge dimensions, even across chunks."""

    start: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if self.start < 0 or min(self.height, self.width) <= 0:
            raise ValueError(f"Invalid media grid {self}")

    @property
    def end(self) -> int:
        return self.start + self.height * self.width

    @property
    def offset(self) -> int:
        return max(self.height, self.width) - self.height * self.width


@dataclass(frozen=True)
class MediaPositions:
    """Signed offset from completed media plus the grids overlapping this chunk."""

    offset: int = 0
    grids: tuple[MediaGrid, ...] = ()

    def validate(self, start: int, end: int) -> None:
        first = self.grids[0].start if self.grids else start
        if not -min(first, start) <= self.offset <= 0:
            raise ValueError(f"Invalid incoming media offset {self.offset} for [{start}, {end})")
        prev = 0
        for grid in self.grids:
            if grid.start < prev or grid.start >= end or grid.end <= start:
                raise ValueError(f"Overlapping, unordered or out-of-chunk grid {grid} for [{start}, {end})")
            prev = grid.end

    def coordinates(self, positions: torch.Tensor) -> torch.Tensor:
        """Logical positions for input rows in any physical order, including SP wraparound."""
        ids = (positions + self.offset).unsqueeze(-1).repeat(1, 3)
        delta = self.offset
        for grid in self.grids:
            mask = (positions >= grid.start) & (positions < grid.end)
            j = positions[mask] - grid.start
            ids[mask] = torch.stack((torch.zeros_like(j), j // grid.width, j % grid.width), dim=-1) + grid.start + delta
            ids[positions >= grid.end] += grid.offset
            delta += grid.offset
        return ids


def pair_axes(mrope_section: Sequence[int]) -> torch.Tensor:
    """Position axis of each rotary pair. GLM cycles T/H/W per pair and advances past exhausted axes."""
    remaining = list(mrope_section)
    axes = []
    for lane in range(sum(remaining)):
        axis = lane % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return torch.tensor(axes)


def chunk_tables(
    start: int,
    chunk_size: int,
    sp: int,
    positions: MediaPositions,
    inv_freq: torch.Tensor,
    axes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """BF16 cos/sin for a validated chunk, in the block-cyclic token input's chip order."""
    local = chunk_size // sp
    rows = torch.tensor(chunk_start_rows(start, sp, local)).unsqueeze(1) + torch.arange(local)
    physical = (rows // local * chunk_size + torch.arange(sp).unsqueeze(1) * local + rows % local).flatten()
    ids = positions.coordinates(physical)
    # Text rows have one position on every axis. Only grid rows need a position per rotary pair.
    angles = torch.outer(ids[:, 0].float(), inv_freq)
    if positions.grids:
        grid = (ids != ids[:, :1]).any(dim=1)
        angles[grid] = ids[grid].index_select(1, axes).float() * inv_freq
    cos, sin = cos_sin_from_angles(angles)
    return cos.bfloat16(), sin.bfloat16()


class ChunkRotaryTables:
    """Own modifications to one persistent indexed table pair, shared across user slots.

    Overwrite the padded chunk on CQ0 before the forward or replay. Remember the aligned
    slabs touched, including both sides of a mid-slab write, until a text chunk restores them.
    No device allocation or readback.
    """

    def __init__(self, setup: RotarySetup, chunk_size: int, tables: dict[str, ttnn.Tensor]) -> None:
        mesh, sp_axis = setup.mesh_device, setup.sp_axis
        self.chunk_size = chunk_size
        self.sp = setup.sp_factor
        self.local = chunk_size // self.sp
        if chunk_size <= 0 or chunk_size % (32 * self.sp):
            raise ValueError("MRoPE requires complete 32-row tiles per SP chip")
        self.inv_freq = setup.inv_freq
        if self.inv_freq.shape != (32,) or self.inv_freq.dtype != torch.float32:
            raise ValueError("GLM-5.4 requires 32 FP32 inverse frequencies")
        self.axes = pair_axes(setup.hf_config.mrope_section)
        if self.axes.shape != self.inv_freq.shape:
            raise ValueError(f"mrope_section {setup.hf_config.mrope_section} must cover every rotary pair")
        self.coords = [
            (ttnn.MeshCoordinate(y, x), (y, x)[sp_axis]) for y in range(mesh.shape[0]) for x in range(mesh.shape[1])
        ]
        self.tables = tables
        self._dirty: set[int] = set()

    def stage(self, start: int, positions: MediaPositions) -> None:
        """Write a full padded chunk after the runtime validates its real bounds and grids."""
        if not (positions.grids or positions.offset):
            self.restore(start)
            return
        self._dirty.update(self._slabs(start))
        self._write(start, positions)

    def restore(self, start: int | None) -> None:
        """Return the modified slabs a text chunk reads to text rotations. A start known only on
        device (None) may read any of them."""
        if not self._dirty:
            return
        for slab in tuple(self._dirty) if start is None else self._dirty & self._slabs(start):
            self._write(slab * self.chunk_size, MediaPositions())
            self._dirty.remove(slab)

    def _slabs(self, start: int) -> set[int]:
        return {start // self.chunk_size, (start + self.chunk_size - 1) // self.chunk_size}

    def _write(self, start: int, positions: MediaPositions) -> None:
        offsets = [row * 64 * 2 for row in chunk_start_rows(start, self.sp, self.local)]
        rows_by_table = chunk_tables(start, self.chunk_size, self.sp, positions, self.inv_freq, self.axes)
        for name, rows in zip(("cos_matrix", "sin_matrix"), rows_by_table):
            # TT BF16 tile order: tile row, tile column, then four 16x16 faces.
            # Region offsets and lengths are whole tile pages, replicated across TP.
            tiles = (
                rows.view(self.sp, -1, 2, 16, 2, 2, 16)
                .permute(0, 1, 4, 2, 5, 3, 6)
                .contiguous()
                .view(torch.int16)
                .numpy()
            )
            ttnn.copy_host_to_device_tensor_regions(
                self.tables[name], [(coord, offsets[chip], tiles[chip]) for coord, chip in self.coords]
            )

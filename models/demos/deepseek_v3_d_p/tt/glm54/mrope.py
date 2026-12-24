# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 prefill rotations for still images.

Image tokens occupy consecutive physical KV rows. Their logical coordinates
share a time index and advance across the merged patch grid. The following
text resumes after the larger grid dimension.
"""

from dataclasses import dataclass

import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions


@dataclass(frozen=True)
class ImageGrid:
    """First physical image token and post-merge dimensions, even across chunks."""

    start: int
    height: int
    width: int

    def __post_init__(self) -> None:
        if self.start < 0 or min(self.height, self.width) <= 0:
            raise ValueError(f"Invalid image grid {self}")

    @property
    def end(self) -> int:
        return self.start + self.height * self.width

    @property
    def offset(self) -> int:
        return max(self.height, self.width) - self.height * self.width


@dataclass(frozen=True)
class ImagePositions:
    """Signed offset from completed images plus the grids overlapping this chunk."""

    offset: int = 0
    grids: tuple[ImageGrid, ...] = ()

    def validate(self, start: int, end: int) -> None:
        first = self.grids[0].start if self.grids else start
        if not -min(first, start) <= self.offset <= 0:
            raise ValueError(f"Invalid incoming image offset {self.offset} for [{start}, {end})")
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


def _axes() -> torch.Tensor:
    # GLM cycles T/H/W per pair and advances past exhausted axes.
    remaining = [8, 12, 12]
    axes = []
    for lane in range(sum(remaining)):
        axis = lane % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return torch.tensor(axes)


_AXES = _axes()
_INV_FREQ = 1.0 / (8_000_000.0 ** (torch.arange(32, dtype=torch.float32) / 32))


def chunk_tables(start: int, chunk_size: int, sp: int, positions: ImagePositions) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 cos/sin in exactly the chip-major order of the block-cyclic token input."""
    if sp <= 0 or chunk_size <= 0 or chunk_size % sp:
        raise ValueError("Chunk size must divide evenly across SP")
    positions.validate(start, start + chunk_size)
    physical = torch.tensor(rotated_chunk_positions(start, sp, chunk_size // sp)).flatten()
    coords = positions.coordinates(physical)
    angles = coords.index_select(1, _AXES).float() * _INV_FREQ
    return tuple(
        x.bfloat16().repeat_interleave(2, dim=1).view(1, 1, chunk_size, 64) for x in (angles.cos(), angles.sin())
    )


class ChunkRotaryTables:
    """Refresh the current slab of the existing tables before dispatch on CQ0.

    Stage every chunk before eager execution or trace replay, including fresh
    text with ImagePositions() when reusing rows previously occupied by images.
    Both MLA and the fused indexer look up rotations at the physical KV offset.
    Each SP chip consumes a contiguous run in its local cache, even when that
    run wraps across global chunks. No new device allocation or captured op.
    """

    def __init__(self, mesh: ttnn.MeshDevice, sp_axis: int, chunk_size: int, tables: dict[str, ttnn.Tensor]) -> None:
        self.chunk_size = chunk_size
        self.sp = mesh.shape[sp_axis]
        self.local = chunk_size // self.sp
        if chunk_size <= 0 or chunk_size % (32 * self.sp):
            raise ValueError("MRoPE requires complete 32-row tiles per SP chip")
        self.coords = [
            (ttnn.MeshCoordinate(y, x), (y, x)[sp_axis]) for y in range(mesh.shape[0]) for x in range(mesh.shape[1])
        ]
        self.tables = tables

    def stage(self, start: int, positions: ImagePositions) -> None:
        if start < 0 or start % 32:
            raise ValueError("MRoPE start must be on the KV tile grid")
        slab, within = divmod(start, self.chunk_size)
        # Number of physical KV rows already owned by each SP chip.
        offsets = [
            (slab * self.local + min(self.local, max(0, within - chip * self.local))) * 64 * 2
            for chip in range(self.sp)
        ]
        for name, rows in zip(("cos_matrix", "sin_matrix"), chunk_tables(start, self.chunk_size, self.sp, positions)):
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU max pool with indices: ``calculate_max_pool_with_indices`` taking the
column-wise arg-max of a values tile in Dest, with an indices tile beside it,
as ``ckernel_sfpu_max_pool_indices.h`` runs it on Quasar.

The kernel folds the rows with a fixed network of SFPSWAPs, and on a tie the
swap keeps the value it already holds, so which index comes out depends on
the network. Both models follow it. ``SfpuModel.Granular`` drives the Vector
Unit through the kernel's instructions, and ``SfpuModel.Simplified`` folds
row 0's columns in torch along the same tree.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence, Tuple, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DataLayout

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    ConfigMod1,
    LaneConfig,
    Mod0,
    SwapMod1,
    VectorUnit,
)
from ..golden import SfpuModel
from .sfpu import (
    _DEST_TILE_ROWS,
    _check_32x32,
    _config_reset,
    _flush,
    _read_dest_tile,
    harness_boot,
)

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

# The load and store modes of the values and of the indices. The indices move
# as opaque bits.
_VALUE_MODE = {DataFormat.Float32: Mod0.FP32, DataFormat.Float16_b: Mod0.BF16}
_INDEX_MODE = {DataFormat.Float32: Mod0.INT32, DataFormat.Float16_b: Mod0.UINT16}
_SECTION_TILES = {DataFormat.Float32: 4, DataFormat.Float16_b: 8}
# SFPSWAP's imm12 bit 0, an fp32 compare.
_FP32_COMPARE = 1
# The 9-row network reduces rows 0 to 8, the generic one all 32.
_SHORT_ROWS = 9
_TILE_ROWS = 32
# Dest address offsets: a face is 16 rows, a load covers 4, bit 1 picks the
# odd columns, and a ROW_MAJOR tile row takes 2 Dest rows.
_FACE = 16
_EVEN, _ODD = 0, 2
_ROW_UNITS = 2
_BLOCK_UNITS = 8 * _ROW_UNITS
_HALF_UNITS = 16 * _ROW_UNITS

# A fold tree: a tile row, or a pair whose first member keeps a tie.
Tree = Union[int, Tuple["Tree", "Tree"]]


def _row_major_block(first: int) -> Tree:
    """``max_pool_sort_row_major_`` on rows `first` to `first` + 7: the even
    rows, then the odd, each folded pairwise."""
    even = ((first, first + 2), (first + 4, first + 6))
    odd = ((first + 1, first + 3), (first + 5, first + 7))
    return (even, odd)


#: Each network's fold. A later block wins a tie against an earlier one, as
#: the kernel swaps it into LReg[0] against the earlier result reloaded.
_TILE_TREE: Tree = ((((0, 1), (2, 3)), ((4, 5), (6, 7))), 8)
_ROW_MAJOR_TREE: Tree = (_row_major_block(0), 8)
_GENERIC_TREE: Tree = (
    (_row_major_block(24), _row_major_block(16)),
    (_row_major_block(8), _row_major_block(0)),
)

Pair = Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class _Unit:
    """The Vector Unit with the kernel's modes: LReg[k] holds a value and
    LReg[k + 4] its index."""

    vu: VectorUnit
    value_mode: Mod0
    index_mode: Mod0

    def load(self, lreg: int, values: torch.Tensor, indices: torch.Tensor) -> None:
        self.vu.sfpload(lreg, self.value_mode, values)
        self.vu.sfpload(lreg + 4, self.index_mode, indices)

    def store(self, lreg: int, values: torch.Tensor, indices: torch.Tensor) -> None:
        self.vu.sfpstore(lreg + 4, self.index_mode, indices)
        self.vu.sfpstore(lreg, self.value_mode, values)

    def swap(self, vc: int, vd: int) -> None:
        """``max_pool_swap_``: the larger value and its index into VC."""
        self.vu.sfpswap(_FP32_COMPARE, vc, vd, SwapMod1.VEC_MIN_MAX)


@dataclass(frozen=True)
class SfpuMaxPoolWithIndices:
    """``calculate_max_pool_with_indices`` on the Dest tiles `values_tile` and
    `indices_tile`.

    Each column's largest value over the network's rows goes to row 0 of the
    values tile, and the indices tile's entry beside it to row 0 of the
    indices tile. `num_rows` up to 9 reduces rows 0 to 8, and more reduces
    all 32, which only the ROW_MAJOR layout has. With `accumulate`, the tiles
    one above the operands hold a running result: chunk 0 overwrites it and
    a later chunk folds into it, the current chunk keeping a tie.

    The kernel leaves other rows of the tiles it writes as scratch. Granular
    models that scratch, and Simplified leaves them as they came in. A value
    below the normal range stores as a zero of its sign, and the indices keep
    their bits.
    """

    values_tile: int
    indices_tile: int
    layout: DataLayout = DataLayout.TILE
    num_rows: int = _SHORT_ROWS
    accumulate: bool = False
    chunk: int = 0

    def __post_init__(self) -> None:
        if not 1 <= self.num_rows <= _TILE_ROWS:
            raise ValueError(f"num_rows must be 1 to 32, got {self.num_rows}")
        generic = self.num_rows > _SHORT_ROWS
        if generic and self.layout != DataLayout.ROW_MAJOR:
            raise ValueError("the 32-row network needs the ROW_MAJOR layout")
        if self.accumulate and not generic:
            raise ValueError("only the 32-row network accumulates")
        if len(set(self._tiles())) != len(self._tiles()):
            raise ValueError(f"the max pool tiles {self._tiles()} overlap")

    def _tiles(self) -> Tuple[int, ...]:
        """The Dest tiles the kernel reads and writes."""
        operands = (self.values_tile, self.indices_tile)
        if not self.accumulate:
            return operands
        return operands + (self.values_tile + 1, self.indices_tile + 1)

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """All the tiles at once, which have to hold the operands and fit a
        Dest section."""
        if dest_format not in _SECTION_TILES:
            raise ValueError(f"a max pool on a {dest_format} Dest is not modelled")
        if max(self._tiles()) >= tiles:
            raise ValueError(f"the max pool reaches Dest tile {max(self._tiles())}")
        if tiles > _SECTION_TILES[dest_format]:
            raise ValueError(
                f"{tiles} tiles do not fit Dest's {_SECTION_TILES[dest_format]}"
            )
        return tiles

    def apply_block(
        self,
        blocks: "DataTransferBlocks",
        tiles: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> List[torch.Tensor]:
        """The Dest tiles holding `tiles` in `dest_format`, once the kernel has
        run on them."""
        self.block_tiles(len(tiles), dest_format)
        _check_32x32(geometry, "the SFPU max pool")
        if model == SfpuModel.Simplified:
            return self._simplified(tiles, dest_format)
        return self._granular(blocks, tiles, dest_format)

    # ------------------------------------------------------------------
    # Granular: the kernel's instructions
    # ------------------------------------------------------------------

    def _granular(
        self,
        blocks: "DataTransferBlocks",
        tiles: Sequence[torch.Tensor],
        dest_format: DataFormat,
    ) -> List[torch.Tensor]:
        dst = blocks.sfpu_dst()
        for tile, values in enumerate(tiles):
            dst.write_values(values, dest_format, row=tile * _DEST_TILE_ROWS)
        # One pass per call the kernel makes: the two top faces of a tilized
        # tile, or the two column parities of a ROW_MAJOR one.
        offset = torch.tensor(
            [0, _FACE] if self.layout == DataLayout.TILE else [_EVEN, _ODD]
        )
        vu = blocks.sfpu_vector_unit(dst, offset.numel())
        harness_boot(vu)
        _config_reset(vu)
        # init_max_pool_with_indices
        vu.sfploadi(0, int(LaneConfig.ENABLE_DEST_INDEX))
        vu.sfpconfig(0, 15, ConfigMod1(0))
        unit = _Unit(vu, _VALUE_MODE[dest_format], _INDEX_MODE[dest_format])
        v = self.values_tile * _DEST_TILE_ROWS + offset
        i = self.indices_tile * _DEST_TILE_ROWS + offset
        if self.num_rows > _SHORT_ROWS:
            self._vu_generic(unit, v, i, offset)
        elif self.layout == DataLayout.TILE:
            self._vu_tile_face(unit, v, i)
        else:
            self._vu_row_major(unit, v, i)
        return [_read_dest_tile(dst, dest_format, tile) for tile in range(len(tiles))]

    @staticmethod
    def _sort_tile(unit: _Unit) -> None:
        """``max_pool_sort_tile_``."""
        unit.vu.sfptransp()
        unit.swap(0, 1)
        unit.swap(2, 3)
        unit.swap(0, 2)
        unit.vu.sfptransp()
        unit.swap(0, 1)
        unit.swap(2, 3)

    @staticmethod
    def _sort_row_major(unit: _Unit) -> None:
        """``max_pool_sort_row_major_``."""
        unit.swap(0, 1)
        unit.swap(2, 3)
        unit.swap(0, 2)
        unit.vu.sfptransp()
        unit.swap(0, 2)
        unit.swap(1, 3)
        unit.vu.sfptransp()

    def _vu_tile_face(self, unit: _Unit, v: torch.Tensor, i: torch.Tensor) -> None:
        """``max_pool_reduce_tile_face_``: rows 0 to 3 and 4 to 7 of each
        column parity, then row 8 folded in by the network's last two swaps."""
        for lreg, address in enumerate((0, 4, 2, 6)):
            unit.load(lreg, v + address, i + address)
        self._sort_tile(unit)
        unit.load(1, v + 8, i + 8)
        unit.load(3, v + 10, i + 10)
        unit.swap(0, 1)
        unit.swap(2, 3)
        unit.store(0, v, i)
        unit.store(2, v + 2, i + 2)

    def _vu_row_major(self, unit: _Unit, v: torch.Tensor, i: torch.Tensor) -> None:
        """``max_pool_reduce_row_major_9_``."""
        self._vu_block(unit, v, i, store=False)
        unit.load(1, v + _BLOCK_UNITS, i + _BLOCK_UNITS)
        unit.swap(0, 1)
        unit.store(0, v, i)

    def _vu_block(
        self, unit: _Unit, v: torch.Tensor, i: torch.Tensor, store: bool
    ) -> None:
        """``max_pool_reduce_8_rows_``: rows two at a time into LReg[0..3]."""
        for lreg in range(4):
            address = lreg * 4
            unit.load(lreg, v + address, i + address)
        self._sort_row_major(unit)
        if store:
            unit.store(0, v, i)

    def _vu_half(
        self, unit: _Unit, v: torch.Tensor, i: torch.Tensor, store: bool
    ) -> None:
        """``max_pool_process_16_rows_``: the first block's result parked at
        its base while the second block takes every LReg."""
        self._vu_block(unit, v, i, store=True)
        self._vu_block(unit, v + _BLOCK_UNITS, i + _BLOCK_UNITS, store=False)
        unit.load(1, v, i)
        unit.swap(0, 1)
        if store:
            unit.store(0, v, i)

    def _vu_generic(
        self, unit: _Unit, v: torch.Tensor, i: torch.Tensor, offset: torch.Tensor
    ) -> None:
        """``_calculate_max_pool_with_indices_generic_`` with
        ``max_pool_final_swap_``."""
        self._vu_half(unit, v, i, store=True)
        self._vu_half(unit, v + _HALF_UNITS, i + _HALF_UNITS, store=False)
        unit.load(1, v, i)
        unit.swap(0, 1)
        if self.accumulate:
            running_v = (self.values_tile + 1) * _DEST_TILE_ROWS + offset
            running_i = (self.indices_tile + 1) * _DEST_TILE_ROWS + offset
            if self.chunk > 0:
                unit.load(1, running_v, running_i)
                unit.swap(0, 1)
            unit.store(0, running_v, running_i)
        unit.store(0, v, i)

    # ------------------------------------------------------------------
    # Simplified: the same tree in torch
    # ------------------------------------------------------------------

    def _rows(self, tile: torch.Tensor) -> torch.Tensor:
        """A Dest tile's top rows, [row, column] in tile order, as float64:
        the two top faces side by side, or the first 32 rows."""
        if self.layout == DataLayout.ROW_MAJOR:
            return tile.to(torch.float64).reshape(_TILE_ROWS, _TILE_ROWS)
        faces = tile.to(torch.float64).reshape(4, _FACE, _FACE)
        return torch.cat([faces[0], faces[1]], dim=1)

    def _write_row0(self, tile: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        """`tile` with tile row 0 set to `row`."""
        out = tile.clone()
        if self.layout == DataLayout.ROW_MAJOR:
            out[:_TILE_ROWS] = row.to(out.dtype)
        else:
            faces = out.view(4, _FACE, _FACE)
            faces[0, 0] = row[:_FACE].to(out.dtype)
            faces[1, 0] = row[_FACE:].to(out.dtype)
        return out

    @staticmethod
    def _fold(tree: Tree, values: torch.Tensor, indices: torch.Tensor) -> Pair:
        """The value and index `tree` leaves per column. The first member of a
        pair keeps a tie and a NaN, as SFPSWAP moves neither."""
        if isinstance(tree, int):
            return values[tree], indices[tree]
        first, second = tree
        kept_v, kept_i = SfpuMaxPoolWithIndices._fold(first, values, indices)
        new_v, new_i = SfpuMaxPoolWithIndices._fold(second, values, indices)
        swap = kept_v < new_v
        return torch.where(swap, new_v, kept_v), torch.where(swap, new_i, kept_i)

    def _simplified(
        self, tiles: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> List[torch.Tensor]:
        if self.num_rows > _SHORT_ROWS:
            tree = _GENERIC_TREE
        elif self.layout == DataLayout.TILE:
            tree = _TILE_TREE
        else:
            tree = _ROW_MAJOR_TREE
        value, index = self._fold(
            tree,
            self._rows(tiles[self.values_tile]),
            self._rows(tiles[self.indices_tile]),
        )
        out = list(tiles)
        if self.accumulate:
            running = (self.values_tile + 1, self.indices_tile + 1)
            if self.chunk > 0:
                value, index = self._fold(
                    (0, 1),
                    torch.stack([value, self._rows(tiles[running[0]])[0]]),
                    torch.stack([index, self._rows(tiles[running[1]])[0]]),
                )
            out[running[0]] = self._write_row0(tiles[running[0]], _flush(value))
            out[running[1]] = self._write_row0(tiles[running[1]], index)
        out[self.values_tile] = self._write_row0(tiles[self.values_tile], _flush(value))
        out[self.indices_tile] = self._write_row0(tiles[self.indices_tile], index)
        return out


__all__ = ["SfpuMaxPoolWithIndices"]

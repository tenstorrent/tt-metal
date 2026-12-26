# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU Welford: the running per-column mean and variance of
``ckernel_sfpu_welfords.h`` on Quasar, over a stream of Dest tiles.

The kernel keeps the running mean and M2 in LReg[4] and LReg[5] from one tile
to the next, across Dest sections too, and folds one tile row at a time with
four SFPMADs, each rounded once to fp32. ``SfpuModel.Granular`` drives the
Vector Unit through the kernel's instructions, and ``SfpuModel.Simplified``
runs the same recurrence in torch on the 32 lanes.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch
from helpers.format_config import DataFormat

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    MadMod1,
    Mod0,
    MovMod1,
    VectorUnit,
    _mad,
    _store_rule,
)
from ..golden import SfpuModel
from .sfpu import (
    _DEST_TILE_ROWS,
    _check_32x32,
    _config_reset,
    _read_dest_tile,
    harness_boot,
)

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

_FORMATS = frozenset({DataFormat.Float32, DataFormat.Float16_b})
_TILE_ROWS = 32
_FACE = 16
_QUAD = 4
_LANES = 32
# The running state and the row body's registers.
_MEAN, _M2, _ALPHA, _RECIP = 4, 5, 6, 7
_ZERO, _MINUS_ONE = 9, 11
# A quad's four loads, LReg[0] to LReg[3]: both column parities of both faces.
_QUAD_LOADS = (0, 2, _FACE, _FACE + 2)
_GROUP_ROWS = 4
_GROUPS = _DEST_TILE_ROWS // _GROUP_ROWS


class WelfordsLayout(Enum):
    """How ``welfords_store_mean_var_to_dst`` lays the result out,
    ``WelfordsOutputLayout``: tile row 0, or the raw lanes of a group slot."""

    ROW = "Row"
    FACE = "Face"


@dataclass(frozen=True)
class WelfordsSlot:
    """Where the kernel stores the state: the mean in Dest tile `dst` of the
    section, M2 or the variance in the tile after it, both in group slot
    `group` (4 Dest rows each). An ungrouped store is slot 0."""

    dst: int = 0
    group: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.group < _GROUPS:
            raise ValueError(f"group must be 0 to {_GROUPS - 1}, got {self.group}")


def _lane_columns() -> torch.Tensor:
    """The tile column each lane tracks once a quad's SFPTRANSP has put a
    tile row across LReg[0] to LReg[3]: lanes 8k to 8k + 7 hold the even or
    odd columns of the left or the right face."""
    lane = torch.arange(_LANES)
    group, column = lane // 8, lane % 8
    return (group // 2) * _FACE + 2 * column + group % 2


_LANE_COLUMNS = _lane_columns()


def _recip(index: int) -> float:
    """1/(index + 1) in fp32, the kernel's LUT entry and its RISC-V fallback
    alike."""
    one = torch.tensor(1.0, dtype=torch.float32)
    return (one / torch.tensor(float(index + 1), dtype=torch.float32)).item()


@dataclass(frozen=True)
class Welfords:
    """``calculate_welfords`` over every tile of the run, then
    ``welfords_store_mean_var_to_dst``.

    The tiles go through Dest `tiles_per_block` at a time (0 is all of them),
    and the state carries across. With `last_tile_rows`, the last tile folds
    only those rows. With `save_after_tiles`, the state goes to `state` before
    that tile, is cleared, and comes back from it, so it passes through the
    Dest format. The result goes to `final` in the last section: tile row 0
    of two tiles in the ROW layout, which zeroes rows 1 to 3, or the raw
    lanes of a group slot in the FACE layout.
    """

    tiles_per_block: int = 0
    last_tile_rows: range = field(default_factory=lambda: range(_TILE_ROWS))
    layout: WelfordsLayout = WelfordsLayout.ROW
    final: WelfordsSlot = WelfordsSlot()
    save_after_tiles: Optional[int] = None
    state: WelfordsSlot = WelfordsSlot()

    def __post_init__(self) -> None:
        rows = self.last_tile_rows
        if rows.step != 1 or rows.start < 0 or rows.stop > _TILE_ROWS:
            raise ValueError(f"last_tile_rows must be a window of the tile, got {rows}")
        if self.layout == WelfordsLayout.ROW and self.final.group:
            raise ValueError("the ROW layout has no grouped variant")

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile at once, as the state runs through all of them. The op
        works through the sections itself."""
        section = self.tiles_per_block or tiles
        if tiles % section:
            raise ValueError(f"{tiles} tiles are not whole sections of {section}")
        if self.final.dst + 1 >= section:
            raise ValueError("the result's two tiles have to fit one section")
        if self.save_after_tiles is not None:
            if not 0 < self.save_after_tiles < tiles:
                raise ValueError("the state is saved strictly inside the stream")
            if self.state.dst + 1 >= self.save_after_tiles % section:
                raise ValueError("both state tiles have to be folded already")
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
        run on the whole stream."""
        if dest_format not in _FORMATS:
            raise ValueError(f"a Welford on a {dest_format} Dest is not modelled")
        self.block_tiles(len(tiles), dest_format)
        _check_32x32(geometry, "the SFPU Welford")
        if model == SfpuModel.Simplified:
            return self._simplified(tiles, dest_format)
        return self._granular(blocks, tiles, dest_format)

    def _rows(self, tile: int, tiles: int) -> range:
        """The rows tile `tile` folds."""
        return self.last_tile_rows if tile == tiles - 1 else range(_TILE_ROWS)

    def _samples(self, tiles: int) -> int:
        return (tiles - 1) * _TILE_ROWS + len(self.last_tile_rows)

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
        vu = blocks.sfpu_vector_unit(dst, 1)
        harness_boot(vu)
        _config_reset(vu)
        self._vu_clear(vu)
        section = self.tiles_per_block or len(tiles)
        out = []
        for start in range(0, len(tiles), section):
            for k in range(section):
                dst.write_values(tiles[start + k], dest_format, row=k * _DEST_TILE_ROWS)
            for k in range(section):
                tile = start + k
                if tile == self.save_after_tiles:
                    self._vu_store_state(vu, self.state)
                    self._vu_clear(vu)
                    self._vu_load_state(vu, self.state)
                self._vu_tile(vu, k, tile * _TILE_ROWS, self._rows(tile, len(tiles)))
            if start + section == len(tiles):
                self._vu_finalize(vu, self._samples(len(tiles)) - 1)
            out += [_read_dest_tile(dst, dest_format, k) for k in range(section)]
        return out

    @staticmethod
    def _address(offset: int) -> torch.Tensor:
        return torch.tensor([offset])

    @staticmethod
    def _vu_clear(vu: VectorUnit) -> None:
        """``welfords_clear_previous_mean_and_m2``."""
        vu.sfploadi(_MEAN, 0.0)
        vu.sfploadi(_M2, 0.0)

    def _vu_store_state(self, vu: VectorUnit, slot: WelfordsSlot) -> None:
        """``welfords_store_mean_m2_to_dst``."""
        base = slot.dst * _DEST_TILE_ROWS + slot.group * _GROUP_ROWS
        vu.sfpstore(_MEAN, Mod0.SRCB, self._address(base))
        vu.sfpstore(_M2, Mod0.SRCB, self._address(base + _DEST_TILE_ROWS))

    def _vu_load_state(self, vu: VectorUnit, slot: WelfordsSlot) -> None:
        """``welfords_load_mean_m2_from_dst``."""
        base = slot.dst * _DEST_TILE_ROWS + slot.group * _GROUP_ROWS
        vu.sfpload(_MEAN, Mod0.SRCB, self._address(base))
        vu.sfpload(_M2, Mod0.SRCB, self._address(base + _DEST_TILE_ROWS))

    @staticmethod
    def _vu_row(vu: VectorUnit, x: int) -> None:
        """``_welfords_row_``: fold the row in LReg[x], with 1/(N + 1) in
        LReg[7]."""
        vu.sfpmad(_MINUS_ONE, _MEAN, x, _ALPHA, MadMod1(0))
        vu.sfpmad(_ALPHA, _RECIP, _MEAN, _MEAN, MadMod1(0))
        vu.sfpmad(_MINUS_ONE, _MEAN, x, x, MadMod1(0))
        vu.sfpmad(_ALPHA, x, _M2, _M2, MadMod1(0))

    def _vu_tile(self, vu: VectorUnit, slot: int, start_idx: int, rows: range) -> None:
        """``calculate_welfords`` on Dest tile `slot` of the section: each
        quad of rows that `rows` touches loaded across LReg[0] to LReg[3],
        and its rows in `rows` folded in order."""
        tile_base = slot * _DEST_TILE_ROWS
        idx = start_idx
        for low in range(0, _TILE_ROWS, _QUAD):
            folded = [k for k in range(_QUAD) if low + k in rows]
            if not folded:
                continue
            pair, quad = divmod(low, _FACE)
            base = tile_base + pair * 2 * _FACE + quad
            vu.sfptransp()
            for lreg, offset in enumerate(_QUAD_LOADS):
                vu.sfpload(lreg, Mod0.SRCB, self._address(base + offset))
            vu.sfptransp()
            for k in folded:
                vu.sfploadi(_RECIP, _recip(idx))
                self._vu_row(vu, k)
                idx += 1

    def _vu_finalize(self, vu: VectorUnit, scale_idx: int) -> None:
        """``welfords_store_mean_var_to_dst``: variance = M2 / (scale_idx + 1)."""
        vu.sfploadi(_RECIP, _recip(scale_idx))
        if self.layout == WelfordsLayout.FACE:
            vu.sfpmad(_RECIP, _M2, _ZERO, _M2, MadMod1(0))
            self._vu_store_state(vu, self.final)
            return
        vu.sfpmov(_MEAN, 0, MovMod1(0))
        for lreg in (1, 2, 3):
            vu.sfploadi(lreg, 0.0)
        vu.sfpmad(_RECIP, _M2, _ZERO, 4, MadMod1(0))
        for lreg in (5, 6, 7):
            vu.sfploadi(lreg, 0.0)
        vu.sfptransp()
        base = self.final.dst * _DEST_TILE_ROWS
        for lreg, offset in enumerate(_QUAD_LOADS):
            vu.sfpstore(lreg, Mod0.SRCB, self._address(base + offset))
            vu.sfpstore(
                lreg + 4, Mod0.SRCB, self._address(base + _DEST_TILE_ROWS + offset)
            )

    # ------------------------------------------------------------------
    # Simplified: the same recurrence in torch
    # ------------------------------------------------------------------

    def _simplified(
        self, tiles: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> List[torch.Tensor]:
        section = self.tiles_per_block or len(tiles)
        out = [tile.clone() for tile in tiles]
        mean = torch.zeros(_LANES, dtype=torch.float64)
        m2 = torch.zeros(_LANES, dtype=torch.float64)
        idx = 0
        for tile, values in enumerate(tiles):
            if tile == self.save_after_tiles:
                first = tile - tile % section
                mean, m2 = self._store_state(
                    out, first, mean, m2, self.state, dest_format
                )
            # [tile row, lane]
            rows = self._tile_rows(values)[:, _LANE_COLUMNS]
            for row in self._rows(tile, len(tiles)):
                x = rows[row]
                recip = _recip(idx)
                alpha = _mad(-1.0, mean, x)
                mean = _mad(alpha, recip, mean)
                beta = _mad(-1.0, mean, x)
                m2 = _mad(alpha, beta, m2)
                idx += 1
        variance = _mad(_recip(self._samples(len(tiles)) - 1), m2, torch.zeros(_LANES))
        first = len(tiles) - section
        if self.layout == WelfordsLayout.FACE:
            self._store_state(out, first, mean, variance, self.final, dest_format)
        else:
            for k, stat in enumerate((mean, variance)):
                tile = out[first + self.final.dst + k]
                rows = self._tile_rows(tile)
                rows[:_GROUP_ROWS] = 0.0
                rows[0, _LANE_COLUMNS] = _store_rule(stat, dest_format)
                out[first + self.final.dst + k] = self._from_rows(rows, tile.dtype)
        return out

    @staticmethod
    def _tile_rows(tile: torch.Tensor) -> torch.Tensor:
        """A tilized Dest tile as [row, column], float64."""
        faces = tile.to(torch.float64).reshape(2, 2, _FACE, _FACE)
        return faces.permute(0, 2, 1, 3).reshape(_TILE_ROWS, _TILE_ROWS)

    @staticmethod
    def _from_rows(rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        faces = rows.reshape(2, _FACE, 2, _FACE).permute(0, 2, 1, 3)
        return faces.reshape(-1).to(dtype)

    @staticmethod
    def _store_state(
        out: List[torch.Tensor],
        first: int,
        mean: torch.Tensor,
        second: torch.Tensor,
        slot: WelfordsSlot,
        dest_format: DataFormat,
    ):
        """The raw lanes of `mean` and `second` into group slot `slot` of the
        section starting at tile `first`, as stored, and the values read
        back: lane 8r + c to Dest row 4g + r, column 2c."""
        lane = torch.arange(_LANES)
        cells = (slot.group * _GROUP_ROWS + lane // 8) * _FACE + 2 * (lane % 8)
        stored = []
        for k, stat in enumerate((mean, second)):
            tile = out[first + slot.dst + k]
            flat = tile.to(torch.float64)
            value = _store_rule(stat, dest_format)
            flat[cells] = value
            out[first + slot.dst + k] = flat.to(tile.dtype)
            stored.append(value)
        return stored[0], stored[1]


__all__ = ["Welfords", "WelfordsLayout", "WelfordsSlot"]

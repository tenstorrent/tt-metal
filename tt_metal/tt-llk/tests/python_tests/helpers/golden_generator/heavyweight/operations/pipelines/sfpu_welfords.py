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
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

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


class TwoPassMode(Enum):
    """How the two-pass kernel runs, its ``TWO_PASS_MODE``."""

    #: Both passes stream every tile through Dest, a section at a time.
    STREAM = 0
    #: Every block runs both passes in place, and the blocks combine into one
    #: state.
    COMBINE = 1
    #: Two blocks in place, each kept in its own group slot.
    SWITCH = 2
    #: One core's view of a width-sharded reduction: each shard folds its own
    #: tiles against the shared anchor, and the shard states merge.
    WIDTH_SHARD = 3


class TwoPassFinalize(Enum):
    """What a STREAM run stores in its last section, ``TWO_PASS_FINALIZE``."""

    #: The mean and the variance, tile row 0 of two tiles.
    ROW = 0
    #: The mean and the variance, the raw lanes of a group slot.
    RAW = 1
    #: The anchor and the anchor less the mean in rows 0 and 16 of one tile,
    #: the variance in row 0 of the next.
    SPLIT = 2
    #: One mean and one variance over every column, each across a group slot.
    COMBINED = 3
    #: The variance alone, tile row 0 of the second tile.
    ROW_VAR_ONLY = 4


@dataclass(frozen=True)
class WelfordsTwoPass:
    """The shifted two-pass per-column statistics of
    ``sfpu_welfords_two_pass_quasar_test.cpp``, over every tile of the run.

    Modelled as ``SfpuModel.Simplified`` only: each statistic is computed on
    the Dest values in torch and rounded once, as the kernel's store rounds
    it. The kernel's shifted sums, one accumulator or two, and the anchor's
    round trip through Dest change only how its sums round, which is left
    out.

    In STREAM mode the tiles go through Dest `tiles_per_block` at a time (0
    is all of them), and the result lands in the last section from its tile
    `final_dst`. COMBINE and SWITCH run blocks of `stats_block_tiles` tiles
    in place: COMBINE keeps the running state (mean and M2) in the raw lanes
    of group 0 of tiles `state_dst` and `state_dst + 1` and stores the mean
    and variance in row 0 of tiles `final_dst` and `final_dst + 1`. SWITCH
    keeps block A in group `group_a` and block B in `group_b` of those state
    tiles: A's mean and variance, B's mean and M2. With `last_tile_rows` the
    last tile folds only those rows.

    WIDTH_SHARD folds the first ``sum(shard_tiles)`` tiles, `shard_tiles[s]`
    of them for shard s, and `last_tile_rows` cuts the last shard's last tile.
    Every shard is shifted by the same anchor, row 0 of tile 0, which the
    kernel never adds back, so row 0 of tile `final_dst` holds the mean of the
    shifted samples and row 0 of the next tile their M2. The compact shard
    states in the tiles from `state_dst` on are not modelled, so those tiles
    keep what they held.
    """

    mode: TwoPassMode = TwoPassMode.STREAM
    finalize: TwoPassFinalize = TwoPassFinalize.ROW
    tiles_per_block: int = 0
    stats_block_tiles: int = 1
    last_tile_rows: range = field(default_factory=lambda: range(_TILE_ROWS))
    final_dst: int = 0
    state_dst: int = 0
    group_a: int = 0
    group_b: int = 0
    #: COMBINED: the variance over every datum, or that times 32.
    average_variance: bool = True
    #: WIDTH_SHARD: the tiles each shard folds, in Dest order.
    shard_tiles: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        rows = self.last_tile_rows
        if rows.step != 1 or rows.start < 0 or rows.stop > _TILE_ROWS:
            raise ValueError(f"last_tile_rows must be a window of the tile, got {rows}")
        sharded = self.mode == TwoPassMode.WIDTH_SHARD
        if sharded != bool(self.shard_tiles):
            raise ValueError("shard_tiles is WIDTH_SHARD's, and WIDTH_SHARD needs it")
        if sharded and (len(self.shard_tiles) < 2 or min(self.shard_tiles) < 1):
            raise ValueError(
                f"the merge needs two or more shards of a tile or more, got "
                f"{self.shard_tiles}"
            )
        if sharded and rows.start != 0:
            raise ValueError("a width shard's short tile counts from row 0")
        for group in (self.group_a, self.group_b):
            WelfordsSlot(group=group)

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile at once. The op works through the sections itself."""
        section = self._section(tiles)
        if tiles % section:
            raise ValueError(f"{tiles} tiles are not whole sections of {section}")
        if self.mode != TwoPassMode.STREAM and tiles % self.stats_block_tiles:
            raise ValueError(
                f"{tiles} tiles are not whole blocks of {self.stats_block_tiles}"
            )
        if self.mode == TwoPassMode.SWITCH and tiles != 2 * self.stats_block_tiles:
            raise ValueError("group switching runs exactly two blocks")
        if self.mode == TwoPassMode.WIDTH_SHARD and sum(self.shard_tiles) > tiles:
            raise ValueError(
                f"shards of {self.shard_tiles} tiles do not fit in {tiles} tiles"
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
        run both passes and stored its result."""
        if dest_format not in _FORMATS:
            raise ValueError(
                f"a two-pass Welford on a {dest_format} Dest is not modelled"
            )
        if model != SfpuModel.Simplified:
            raise ValueError(
                "the two-pass Welford is modelled as SfpuModel.Simplified only"
            )
        self.block_tiles(len(tiles), dest_format)
        _check_32x32(geometry, "the SFPU two-pass Welford")
        out = [tile.clone() for tile in tiles]
        count = len(tiles)
        if self.mode == TwoPassMode.STREAM:
            self._stream(out, tiles, dest_format)
        elif self.mode == TwoPassMode.WIDTH_SHARD:
            # Only the last of the folded tiles is cut, as the run passes more.
            rows = self._rows(
                tiles[: sum(self.shard_tiles)], range(sum(self.shard_tiles))
            )
            shifted = rows - rows[0]
            mean = shifted.mean(dim=0)
            m2 = ((shifted - mean) ** 2).sum(dim=0)
            self._store_rows(out, self.final_dst, (mean, m2), dest_format)
        elif self.mode == TwoPassMode.COMBINE:
            mean, m2, var = self._stats(tiles, range(count))
            self._store_raw(out, self.state_dst, 0, (mean, m2), dest_format)
            self._store_rows(out, self.final_dst, (mean, var), dest_format)
        else:
            block = self.stats_block_tiles
            mean_a, _, var_a = self._stats(tiles, range(block))
            mean_b, m2_b, _ = self._stats(tiles, range(block, count))
            self._store_raw(
                out, self.state_dst, self.group_b, (mean_b, m2_b), dest_format
            )
            self._store_raw(
                out, self.state_dst, self.group_a, (mean_a, var_a), dest_format
            )
        return out

    def _section(self, tiles: int) -> int:
        if self.mode == TwoPassMode.STREAM:
            return self.tiles_per_block or tiles
        return tiles

    def _rows(self, tiles: Sequence[torch.Tensor], which: range) -> torch.Tensor:
        """The rows of tiles `which` the kernel folds, ``[row, column]``."""
        last = len(tiles) - 1
        rows = [
            Welfords._tile_rows(tiles[t])[
                self.last_tile_rows if t == last else slice(None)
            ]
            for t in which
        ]
        return torch.cat(rows)

    def _stats(self, tiles: Sequence[torch.Tensor], which: range):
        """Per column: the mean, M2 and the population variance."""
        rows = self._rows(tiles, which)
        mean = rows.mean(dim=0)
        m2 = ((rows - mean) ** 2).sum(dim=0)
        return mean, m2, m2 / rows.shape[0]

    def _stream(
        self,
        out: List[torch.Tensor],
        tiles: Sequence[torch.Tensor],
        dest_format: DataFormat,
    ) -> None:
        count = len(tiles)
        first = count - self._section(count)
        final = first + self.final_dst
        mean, _, var = self._stats(tiles, range(count))
        if self.finalize == TwoPassFinalize.ROW:
            self._store_rows(out, final, (mean, var), dest_format)
        elif self.finalize == TwoPassFinalize.ROW_VAR_ONLY:
            self._store_rows(out, final + 1, (var,), dest_format)
        elif self.finalize == TwoPassFinalize.RAW:
            self._store_raw(out, final, self.group_a, (mean, var), dest_format)
        elif self.finalize == TwoPassFinalize.SPLIT:
            anchor = self._rows(tiles, range(1))[0]
            self._store_rows(out, final, (anchor,), dest_format)
            self._store_rows(out, final, (anchor - mean,), dest_format, row=_FACE)
            self._store_rows(out, final + 1, (var,), dest_format)
        else:
            rows = self._rows(tiles, range(count))
            total_mean = rows.mean()
            total_var = ((rows - total_mean) ** 2).mean()
            if not self.average_variance:
                total_var = total_var * _TILE_ROWS
            self._store_broadcast(
                out, final, total_mean, range(_GROUP_ROWS), dest_format
            )
            self._store_broadcast(out, final + 1, total_var, range(1), dest_format)

    @staticmethod
    def _store_rows(
        out: List[torch.Tensor],
        first: int,
        stats: Sequence[torch.Tensor],
        dest_format: DataFormat,
        row: int = 0,
    ) -> None:
        """Each of `stats` into row `row` of its tile from `first` on, and the
        three rows after it cleared."""
        for k, stat in enumerate(stats):
            tile = out[first + k]
            rows = Welfords._tile_rows(tile)
            rows[row : row + _GROUP_ROWS] = 0.0
            rows[row] = _store_rule(stat, dest_format)
            out[first + k] = Welfords._from_rows(rows, tile.dtype)

    @staticmethod
    def _store_raw(
        out: List[torch.Tensor],
        first: int,
        group: int,
        stats: Sequence[torch.Tensor],
        dest_format: DataFormat,
    ) -> None:
        """Each of the per-column `stats` into the raw lanes of group slot
        `group` of its tile from `first` on."""
        lane_order = [stat[_LANE_COLUMNS] for stat in stats]
        Welfords._store_state(
            out, first, *lane_order, WelfordsSlot(group=group), dest_format
        )

    def _store_broadcast(
        self,
        out: List[torch.Tensor],
        tile: int,
        value: torch.Tensor,
        rows: range,
        dest_format: DataFormat,
    ) -> None:
        """`value` in every column of rows `rows` of group slot `group_a`,
        as the kernel stores one scalar once per column parity."""
        flat = out[tile].to(torch.float64)
        stored = _store_rule(value.reshape(1), dest_format)
        for row in rows:
            start = (self.group_a * _GROUP_ROWS + row) * _FACE
            flat[start : start + _FACE] = stored
        out[tile] = flat.to(out[tile].dtype)


__all__ = [
    "TwoPassFinalize",
    "TwoPassMode",
    "Welfords",
    "WelfordsLayout",
    "WelfordsSlot",
    "WelfordsTwoPass",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU reshuffle rows: ``ckernel_sfpu_reshuffle_rows.h`` on Quasar, which
adds each row of an input Dest tile into the row of the next Dest tile that a
mask names.

The kernel loads the input quad of four rows once, then for each of its rows
loads the target's quad from the accumulator tile, SFPTRANSPs so that every
register holds one tile row, adds ``in * 1.0 + out`` rounded once to fp32,
SFPTRANSPs back and stores the quad. So each add reads the accumulator as
Dest holds it, already stored into the Dest format, and a Float16_b Dest
truncates every store. ``SfpuModel.Granular`` drives the Vector Unit through
those instructions, and ``SfpuModel.Simplified`` runs the same adds in torch
on the 32 columns.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Sequence, Tuple

import torch
from helpers.format_config import DataFormat

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    MadMod1,
    Mod0,
    VectorUnit,
    _mad,
    _store_rule,
)
from ..golden import SfpuModel
from .sfpu import (
    _DEST_TILE_ROWS,
    _FLOAT_FORMATS,
    _ONE,
    _check_32x32,
    _read_dest_tile,
    harness_boot,
)
from .sfpu_ema import _QUAD, _QUAD_OFFSETS, _TILE_ROWS, _from_rows, _tile_rows

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

_IN_BANK, _OUT_BANK = 0, 4
_FACE_ROWS = 16


def _quad_address(row: int) -> int:
    """``_reshuffle_quad_addr_``: the Dest row of the quad holding tile row
    `row`. Rows 16 to 31 sit one face further on."""
    return (row & ~(_QUAD - 1)) + (row & _FACE_ROWS)


@dataclass(frozen=True)
class ReshuffleRows:
    """``calculate_reshuffle_rows`` on every (input, accumulator) pair of
    Dest tiles of the run, tiles 2k and 2k + 1.

    Row i of the input is added into row ``mask[i]`` of the accumulator, in
    row order, and an entry of 32 or more skips the row. Several rows may
    share a target. The input tile is never stored to, so it comes back as it
    was.
    """

    mask: Tuple[int, ...]

    def __post_init__(self):
        if len(self.mask) != _TILE_ROWS:
            raise ValueError(
                f"the mask needs {_TILE_ROWS} entries, got {len(self.mask)}"
            )

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile, as whole pairs."""
        if tiles % 2:
            raise ValueError(
                f"reshuffle rows needs whole tile pairs, got {tiles} tiles"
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
        """Every tile of the block, held in `dest_format`, once the kernel has
        run on each pair."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"reshuffle rows on a {dest_format} Dest is not modelled")
        _check_32x32(geometry, "the SFPU reshuffle rows")
        out: List[torch.Tensor] = []
        for pair in range(0, len(tiles), 2):
            source, accumulator = tiles[pair], tiles[pair + 1]
            if model == SfpuModel.Simplified:
                result = self._simplified(source, accumulator, dest_format)
            else:
                result = self._granular(blocks, source, accumulator, dest_format)
            out += [source, result]
        return out

    def _targets(self):
        """(input row, accumulator row) for every row the mask keeps."""
        return [
            (row, target) for row, target in enumerate(self.mask) if target < _TILE_ROWS
        ]

    # ------------------------------------------------------------------
    # Granular: the kernel's instructions
    # ------------------------------------------------------------------

    def _granular(
        self,
        blocks: "DataTransferBlocks",
        source: torch.Tensor,
        accumulator: torch.Tensor,
        dest_format: DataFormat,
    ) -> torch.Tensor:
        dst = blocks.sfpu_dst()
        dst.write_values(source, dest_format, row=0)
        dst.write_values(accumulator, dest_format, row=_DEST_TILE_ROWS)
        vu = blocks.sfpu_vector_unit(dst, 1)
        harness_boot(vu)
        loaded_group = None
        for row, target in self._targets():
            group = row - row % _QUAD
            if group != loaded_group:
                self._quad(vu, _IN_BANK, _quad_address(group), load=True)
                loaded_group = group
            out_address = _DEST_TILE_ROWS + _quad_address(target)
            self._quad(vu, _OUT_BANK, out_address, load=True)
            vu.sfptransp()
            out_reg = _OUT_BANK + target % _QUAD
            vu.sfpmad(_IN_BANK + row % _QUAD, _ONE, out_reg, out_reg, MadMod1(0))
            vu.sfptransp()
            self._quad(vu, _OUT_BANK, out_address, load=False)
        return _read_dest_tile(dst, dest_format, 1)

    @staticmethod
    def _quad(vu: VectorUnit, bank: int, base: int, load: bool) -> None:
        """The four SFPLOADs or SFPSTOREs of a quad: both column parities of
        both faces of a face pair."""
        for lreg, offset in enumerate(_QUAD_OFFSETS):
            address = torch.tensor([base + offset])
            if load:
                vu.sfpload(bank + lreg, Mod0.SRCB, address)
            else:
                vu.sfpstore(bank + lreg, Mod0.SRCB, address)

    # ------------------------------------------------------------------
    # Simplified: the same adds in torch
    # ------------------------------------------------------------------

    def _simplified(
        self,
        source: torch.Tensor,
        accumulator: torch.Tensor,
        dest_format: DataFormat,
    ) -> torch.Tensor:
        rows = _tile_rows(source)
        result = _tile_rows(accumulator)
        for row, target in self._targets():
            result[target] = _store_rule(
                _mad(rows[row], 1.0, result[target]), dest_format
            )
        return _from_rows(result, accumulator.dtype)


__all__ = ["ReshuffleRows"]

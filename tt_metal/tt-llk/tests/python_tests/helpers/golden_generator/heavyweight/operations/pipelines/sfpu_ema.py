# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU EMA: the column-wise exponential moving average of
``ckernel_sfpu_ema.h`` on Quasar, ``y = alpha * y_prev + beta * x``, down a
stream of Dest tiles.

The kernel keeps the last output row in LReg[4] from one tile to the next, so
the chain runs top to bottom through every tile of the run. Each row costs two
SFPMADs, each rounded once to fp32: ``beta * x + 0`` and then
``alpha * y_prev`` plus that. The output goes to the Dest tile after the
input, which the pack reads. ``SfpuModel.Granular`` drives the Vector Unit
through the kernel's instructions, and ``SfpuModel.Simplified`` runs the same
recurrence in torch on the 32 columns.
"""

import struct
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, List, Sequence

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import Transpose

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
from .datacopy import _transposed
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
_CARRY, _ALPHA, _BETA = 4, 5, 6
_ZERO = 9
# A quad's four loads and stores, LReg[0] to LReg[3]: both column parities
# of both faces of a face pair.
_QUAD_OFFSETS = (0, 2, _FACE, _FACE + 2)


def _fp32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _tile_rows(tile: torch.Tensor) -> torch.Tensor:
    """A tilized Dest tile as [row, column], float64."""
    faces = tile.to(torch.float64).reshape(2, 2, _FACE, _FACE)
    return faces.permute(0, 2, 1, 3).reshape(_TILE_ROWS, _TILE_ROWS)


def _from_rows(rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[row, column] back to a tilized Dest tile of `dtype`."""
    faces = rows.reshape(2, _FACE, 2, _FACE).permute(0, 2, 1, 3)
    return faces.reshape(-1).to(dtype)


class EmaChain(Enum):
    """Where the carry starts again from zero."""

    #: Once, so the chain runs through every tile of the run.
    RUN = auto()
    #: At every tile, as ``ema_tile`` with `first` set on each call.
    TILE = auto()


@dataclass(frozen=True)
class Ema:
    """``calculate_ema`` on every tile of the run, the input of each in one
    Dest tile and its output in the next.

    `alpha_bits` and `beta_bits` are the fp32 weights the kernel loads, as
    bit patterns. The carry starts at zero, as ``ema_clear_previous_output``
    leaves it, once for the run or at every tile as `chain` says. With
    `transpose_dest`, ``transpose_dest`` transposes each input tile in Dest
    first, which moves every value exactly.

    `apply_block` returns, for each input tile, the output tile the pack
    reads.
    """

    alpha_bits: int
    beta_bits: int
    transpose_dest: Transpose = Transpose.No
    chain: EmaChain = EmaChain.RUN

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The output stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile at once, as the carry runs through all of them."""
        return tiles

    def apply_block(
        self,
        blocks: "DataTransferBlocks",
        tiles: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> List[torch.Tensor]:
        """The output tile of each of `tiles`, held in `dest_format`, once the
        kernel has run on the whole stream."""
        if dest_format not in _FORMATS:
            raise ValueError(f"an EMA on a {dest_format} Dest is not modelled")
        _check_32x32(geometry, "the SFPU EMA")
        inputs = [self._input(tile) for tile in tiles]
        if model == SfpuModel.Simplified:
            return self._simplified(inputs, dest_format)
        return self._granular(blocks, inputs, dest_format)

    def _input(self, tile: torch.Tensor) -> torch.Tensor:
        if self.transpose_dest == Transpose.Yes:
            return _transposed(tile, swap_faces=True)
        return tile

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
        vu.sfploadi(_ALPHA, _fp32(self.alpha_bits))
        vu.sfploadi(_BETA, _fp32(self.beta_bits))
        vu.sfploadi(_CARRY, 0.0)
        out = []
        # Where each tile sits in Dest does not matter to the chain, so every
        # tile runs with its input in Dest tile 0 and its output in tile 1,
        # which holds the Dest format before the first store.
        dst.write_values(torch.zeros_like(tiles[0]), dest_format, row=_DEST_TILE_ROWS)
        for tile in tiles:
            if self.chain == EmaChain.TILE:
                vu.sfploadi(_CARRY, 0.0)
            dst.write_values(tile, dest_format, row=0)
            self._vu_tile(vu)
            out.append(_read_dest_tile(dst, dest_format, 1))
        return out

    @staticmethod
    def _address(offset: int) -> torch.Tensor:
        return torch.tensor([offset])

    def _vu_tile(self, vu: VectorUnit) -> None:
        """``calculate_ema`` on Dest tile 0, into tile 1. The SFPTRANSP around
        the tile and the pair in each quad leave LReg[4] to LReg[7] as they
        were for the MADs."""
        vu.sfptransp()
        for pair in range(2):
            for quad in range(0, _FACE, _QUAD):
                self._vu_quad(vu, pair * 2 * _FACE + quad)
        vu.sfptransp()

    def _vu_quad(self, vu: VectorUnit, base: int) -> None:
        """``_calculate_ema_row_quad_``: four tile rows, LReg[j] holding row j
        once transposed."""
        for lreg, offset in enumerate(_QUAD_OFFSETS):
            vu.sfpload(lreg, Mod0.SRCB, self._address(base + offset))
        vu.sfptransp()
        plain = MadMod1(0)
        vu.sfpmad(_BETA, 0, _ZERO, 0, plain)
        vu.sfpmad(_BETA, 1, _ZERO, 1, plain)
        vu.sfpmad(_ALPHA, _CARRY, 0, 0, plain)
        vu.sfpmad(_BETA, 2, _ZERO, 2, plain)
        vu.sfpmad(_ALPHA, 0, 1, 1, plain)
        vu.sfpmad(_BETA, 3, _ZERO, 3, plain)
        vu.sfpmad(_ALPHA, 1, 2, 2, plain)
        vu.sfpmad(_ALPHA, 2, 3, 3, plain)
        vu.sfpmov(3, _CARRY, MovMod1(0))
        vu.sfptransp()
        out = base + _DEST_TILE_ROWS
        for lreg, offset in enumerate(_QUAD_OFFSETS):
            vu.sfpstore(lreg, Mod0.SRCB, self._address(out + offset))

    # ------------------------------------------------------------------
    # Simplified: the same recurrence in torch
    # ------------------------------------------------------------------

    def _simplified(
        self, tiles: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> List[torch.Tensor]:
        alpha = torch.tensor(_fp32(self.alpha_bits), dtype=torch.float64)
        beta = torch.tensor(_fp32(self.beta_bits), dtype=torch.float64)
        zero = torch.zeros(_TILE_ROWS, dtype=torch.float64)
        carry = zero
        out = []
        for values in tiles:
            if self.chain == EmaChain.TILE:
                carry = zero
            rows = _tile_rows(values)
            result = torch.empty_like(rows)
            for row in range(_TILE_ROWS):
                carry = _mad(alpha, carry, _mad(beta, rows[row], zero))
                result[row] = _store_rule(carry, dest_format)
            out.append(_from_rows(result, values.dtype))
        return out


__all__ = ["Ema", "EmaChain"]

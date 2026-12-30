# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU cumsum and cumprod: the column-wise scans of ``ckernel_sfpu_cumsum.h``
on Quasar, in place on one Dest tile. Cumprod is the same tile walk with the
product body.

The kernel walks the tile in quads of four rows, on LReg[0..3] and
LReg[4..7] in turn. SFPTRANSP gives each register of the quad's bank one
whole tile row, four SFPADDs (SFPMULs) chain the running total (product) down
them, and the last one is the next quad's carry. Each add is
``1.0 * carry + row`` and each multiply ``carry * row + 0.0``, rounded once
to fp32, and the carry stays in its register at full width while every row
is stored into the Dest format. ``SfpuModel.Granular`` drives the Vector Unit
through those instructions, and ``SfpuModel.Simplified`` runs the same chain
in torch on the 32 columns.
"""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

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
from .sfpu import _FLOAT_FORMATS, _ONE, _ZERO, _check_32x32, harness_boot
from .sfpu_ema import _FACE, _QUAD, _QUAD_OFFSETS, _TILE_ROWS, _from_rows, _tile_rows

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

_BANK_A, _BANK_B = 0, 4


class Scan(Enum):
    """The chain the tile walk runs down each column: ``_scan_init_``'s
    PRODUCT."""

    SUM = "sum"
    PRODUCT = "product"


@dataclass(frozen=True)
class Cumsum:
    """``calculate_cumsum`` with `first` set, on one Dest tile in place: each
    row becomes the sum of itself and every row above it in its column. With
    `scan` PRODUCT it is ``calculate_cumprod``, the product instead. The carry
    starts at zero (one), so tiles are independent."""

    scan: Scan = Scan.SUM

    @property
    def runs_on_sfpu(self) -> bool:
        """Always."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The cumulative sum (product) of one Dest tile holding
        `dest_format`, as the new Dest."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(
                f"a cum{self.scan.value} on a {dest_format} Dest is not modelled"
            )
        _check_32x32(geometry, "the SFPU cumsum")
        if model == SfpuModel.Simplified:
            return self._simplified(dest_values, dest_format)
        dst = blocks.sfpu_dst()
        dst.write_values(dest_values, dest_format)
        vu = blocks.sfpu_vector_unit(dst, 1)
        harness_boot(vu)
        # `first` seeds the whole carry bank, as SFPTRANSP mixes all of it.
        seed = _ONE if self.scan == Scan.PRODUCT else _ZERO
        for reg in range(_BANK_B, _BANK_B + _QUAD):
            vu.sfpmov(seed, reg, MovMod1(0))
        quad = 0
        for pair in range(2):
            for row in range(0, _FACE, _QUAD):
                bank = _BANK_A if quad % 2 == 0 else _BANK_B
                self._vu_quad(vu, bank, pair * 2 * _FACE + row)
                quad += 1
        return dst.read_values(dest_format, dest_values.numel())

    def _vu_quad(self, vu: VectorUnit, bank: int, base: int) -> None:
        """``_calculate_scan_row_quad_``: the carry is the last register of
        the other bank, which the two SFPTRANSPs leave as they found it."""
        other = _BANK_B if bank == _BANK_A else _BANK_A
        addresses = [torch.tensor([base + offset]) for offset in _QUAD_OFFSETS]
        for j, address in enumerate(addresses):
            vu.sfpload(bank + j, Mod0.SRCB, address)
        vu.sfptransp()
        previous = other + _QUAD - 1
        for j in range(_QUAD):
            if self.scan == Scan.PRODUCT:
                vu.sfpmad(previous, bank + j, _ZERO, bank + j, MadMod1(0))
            else:
                vu.sfpmad(_ONE, previous, bank + j, bank + j, MadMod1(0))
            previous = bank + j
        vu.sfptransp()
        for j, address in enumerate(addresses):
            vu.sfpstore(bank + j, Mod0.SRCB, address)

    def _simplified(
        self, dest_values: torch.Tensor, dest_format: DataFormat
    ) -> torch.Tensor:
        rows = _tile_rows(dest_values)
        product = self.scan == Scan.PRODUCT
        carry = (torch.ones if product else torch.zeros)(
            _TILE_ROWS, dtype=torch.float64
        )
        result = torch.empty_like(rows)
        for row in range(_TILE_ROWS):
            if product:
                carry = _mad(carry, rows[row], torch.zeros_like(carry))
            else:
                carry = _mad(1.0, carry, rows[row])
            result[row] = _store_rule(carry, dest_format)
        return _from_rows(result, dest_values.dtype)


__all__ = ["Cumsum", "Scan"]

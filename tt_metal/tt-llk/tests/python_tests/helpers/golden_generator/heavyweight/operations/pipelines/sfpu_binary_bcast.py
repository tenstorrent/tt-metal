# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU column broadcast: the entry points of ``ckernel_sfpu_binary_bcast.h``
on Quasar, a binop against column 0 of a second Dest tile and the fused
normalisations built on it, and the parked-scalar multiply of
``ckernel_sfpu_bcast_scalar.h`` that reuses its broadcast.

Each runs band by band, four tile rows at a time. Column 0 of a statistics
tile reaches the 8 lanes of each row through a bit mask, rotates and ORs,
which copy it bit for bit and never read the other columns, so an Inf or a
NaN there cannot reach the result. Every add, subtract and multiply is one
SFPMAD, rounded once to fp32, and only the store narrows to the Dest format.
``SfpuModel.Granular`` drives the Vector Unit through the kernel's loads,
SFPMADs, SFPTRANSP and stores, and ``SfpuModel.Simplified`` computes the same
values on whole tiles in torch.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import BcastKernel, MathOperation, VectorMode

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    ConfigMod1,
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
_BAND = 4
_BANDS = _FACE // _BAND
# The registers the kernel names.
_BCAST, _TMP, _SCRATCH = 0, 2, 7
_DATA = (1, 3, 4, 5)
_SCALAR_MEAN, _SCALAR_INV_STD = 6, 7
_ZERO, _ONE = 9, 10
# A band's four loads and stores: both column parities of both faces.
_BAND_OFFSETS = (0, 2, _FACE, _FACE + 2)
_BINOPS = (
    MathOperation.SfpuElwadd,
    MathOperation.SfpuElwsub,
    MathOperation.SfpuElwmul,
)
#: The Dest tiles each entry point reads, as the test stages them: the data
#: tile (written in place) first.
_READS: Dict[BcastKernel, int] = {
    BcastKernel.COL_FULL: 2,
    BcastKernel.COL_ROWS_0_15: 2,
    BcastKernel.COL_BAND: 2,
    BcastKernel.NORMALIZE_COL: 3,
    BcastKernel.NORMALIZE_COL_TWO_TILES: 4,
    BcastKernel.RESIDUAL_NORMALIZE_COL: 4,
    BcastKernel.NORMALIZE_SCALAR: 3,
}
_BINOP_KERNELS = (BcastKernel.COL_FULL, BcastKernel.COL_ROWS_0_15, BcastKernel.COL_BAND)


@dataclass(frozen=True)
class SfpuBinaryBcast:
    """One entry point of ``ckernel_sfpu_binary_bcast.h`` on the Dest tiles
    of the run, each written in place over Dest tile 0 (tiles 0 and 1 for the
    two-tile form):

    - COL_FULL, COL_ROWS_0_15, COL_BAND: tile 0 `binop` column 0 of tile 1,
      over all rows, rows 0 to 15, or the band `data_band` against the column
      band `bcast_band` (4 rows each, 0 to 3).
    - NORMALIZE_COL: (tile 0 - mean) * inv_std, column 0 of tiles 1 and 2.
    - NORMALIZE_COL_TWO_TILES: tiles 0 and 1, with tiles 2 and 3 the stats.
    - RESIDUAL_NORMALIZE_COL: (tile 0 + tile 1 - mean) * inv_std, column 0 of
      tiles 2 and 3.
    - NORMALIZE_SCALAR: (tile 0 - mean) * inv_std, element [0, 0] of tiles 1
      and 2.

    The fused forms always run the multiply, so `binop` is for the first
    three. `apply_block` returns every tile of the run, as Dest holds them
    after.
    """

    kernel: BcastKernel
    binop: MathOperation = MathOperation.SfpuElwmul
    data_band: int = 0
    bcast_band: int = 0

    def __post_init__(self) -> None:
        if self.binop not in _BINOPS:
            raise ValueError(f"the column broadcast has no {self.binop.name}")
        if self.kernel not in _BINOP_KERNELS and self.binop != MathOperation.SfpuElwmul:
            raise ValueError(f"{self.kernel.name} always runs the multiply")
        for band in (self.data_band, self.bcast_band):
            if not 0 <= band < _BANDS:
                raise ValueError(f"a band is 0 to {_BANDS - 1}, got {band}")
        if self.kernel != BcastKernel.COL_BAND and (self.data_band or self.bcast_band):
            raise ValueError("only COL_BAND takes band indices")

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile at once, as the kernel reads several."""
        if tiles < _READS[self.kernel]:
            raise ValueError(
                f"{self.kernel.name} reads {_READS[self.kernel]} Dest tiles, got {tiles}"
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
        """The Dest tiles holding `tiles` in `dest_format`, once the kernel
        has run."""
        if dest_format not in _FORMATS:
            raise ValueError(
                f"a column broadcast on a {dest_format} Dest is not modelled"
            )
        self.block_tiles(len(tiles), dest_format)
        _check_32x32(geometry, "the SFPU column broadcast")
        if model == SfpuModel.Simplified:
            return self._simplified(tiles, dest_format)
        return self._granular(blocks, tiles, dest_format)

    def _bands(self) -> List[int]:
        """The Dest row offset of each band the kernel runs, within a tile."""
        if self.kernel == BcastKernel.COL_BAND:
            return [self.data_band * _BAND]
        pairs = 1 if self.kernel == BcastKernel.COL_ROWS_0_15 else 2
        return [
            pair * 2 * _FACE + band * _BAND
            for pair in range(pairs)
            for band in range(_BANDS)
        ]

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
        for k, tile in enumerate(tiles):
            dst.write_values(tile, dest_format, row=k * _DEST_TILE_ROWS)
        if self.kernel == BcastKernel.NORMALIZE_SCALAR:
            self._vu_scalar_load(vu)
        for offset in self._bands():
            self._vu_band(vu, offset)
        return [_read_dest_tile(dst, dest_format, k) for k in range(len(tiles))]

    @staticmethod
    def _address(tile: int, offset: int) -> torch.Tensor:
        return torch.tensor([tile * _DEST_TILE_ROWS + offset])

    @staticmethod
    def _fold(vu: VectorUnit, reg: int) -> None:
        """``binary_bcast_col_fold_`` and its stage 3: lane 0 of each row of 8
        lanes in LReg[`reg`] copied to all 8. The kernel masks and ORs the
        words, which copies the value bit for bit, so this writes that value
        (bitwise ops on float words are outside the values model)."""
        rows = vu.lreg[reg].reshape(vu.passes, _BAND, 8)
        folded = rows[..., :1].expand(-1, -1, 8).reshape(vu.passes, -1)
        vu._write(reg, folded, vu.lane_enabled())  # pylint: disable=protected-access

    def _vu_load_band(self, vu: VectorUnit, tile: int, offset: int) -> None:
        for lreg, column in zip(_DATA, _BAND_OFFSETS):
            vu.sfpload(lreg, Mod0.SRCB, self._address(tile, offset + column))

    def _vu_store_band(self, vu: VectorUnit, tile: int, offset: int) -> None:
        for lreg, column in zip(_DATA, _BAND_OFFSETS):
            vu.sfpstore(lreg, Mod0.SRCB, self._address(tile, offset + column))

    def _vu_broadcast(self, vu: VectorUnit, reg: int, tile: int, offset: int) -> None:
        """Column 0 of the band at `offset` of Dest tile `tile`, in every lane
        of its row."""
        vu.sfpload(reg, Mod0.SRCB, self._address(tile, offset))
        self._fold(vu, reg)

    @staticmethod
    def _vu_binop(vu: VectorUnit, op: MathOperation, by: int) -> None:
        """``binary_bcast_op_`` on all four data registers."""
        for lreg in _DATA:
            if op == MathOperation.SfpuElwmul:
                vu.sfpmad(lreg, by, _ZERO, lreg, MadMod1(0))
            elif op == MathOperation.SfpuElwsub:
                vu.sfpmad(_ONE, lreg, by, lreg, MadMod1.NEGATE_VC)
            else:
                vu.sfpmad(_ONE, lreg, by, lreg, MadMod1(0))

    def _vu_centre_and_scale(
        self, vu: VectorUnit, inv_std_tile: int, offset: int
    ) -> None:
        """``normalize_bcast_col_centre_and_scale_``, with the mean in
        LReg[7]."""
        self._vu_broadcast(vu, _BCAST, inv_std_tile, offset)
        self._vu_binop(vu, MathOperation.SfpuElwsub, _SCRATCH)
        self._vu_binop(vu, MathOperation.SfpuElwmul, _BCAST)

    def _vu_mean(self, vu: VectorUnit, mean_tile: int, offset: int) -> None:
        """``normalize_bcast_col_mean_``: the mean into LReg[7]."""
        self._vu_broadcast(vu, _BCAST, mean_tile, offset)
        vu.sfpmov(_BCAST, _SCRATCH, MovMod1(0))

    def _vu_scalar_load(self, vu: VectorUnit) -> None:
        """``normalize_bcast_scalar_load_``: mean[0][0] into every lane of
        LReg[6] and inv_std[0][0] into every lane of LReg[7]."""
        self._vu_broadcast(vu, 0, 1, 0)
        self._vu_broadcast(vu, 4, 2, 0)
        for lreg in (1, 2, 3):
            vu.sfpmov(0, lreg, MovMod1(0))
        for lreg in (5, 6, 7):
            vu.sfpmov(4, lreg, MovMod1(0))
        vu.sfptransp()
        vu.sfpmov(0, _SCALAR_MEAN, MovMod1(0))
        vu.sfpmov(4, _SCALAR_INV_STD, MovMod1(0))

    def _vu_band(self, vu: VectorUnit, offset: int) -> None:
        kernel = self.kernel
        if kernel in _BINOP_KERNELS:
            bcast_offset = (
                self.bcast_band * _BAND if kernel == BcastKernel.COL_BAND else offset
            )
            self._vu_broadcast(vu, _BCAST, 1, bcast_offset)
            self._vu_load_band(vu, 0, offset)
            self._vu_binop(vu, self.binop, _BCAST)
            self._vu_store_band(vu, 0, offset)
        elif kernel == BcastKernel.NORMALIZE_SCALAR:
            self._vu_load_band(vu, 0, offset)
            self._vu_binop(vu, MathOperation.SfpuElwsub, _SCALAR_MEAN)
            self._vu_binop(vu, MathOperation.SfpuElwmul, _SCALAR_INV_STD)
            self._vu_store_band(vu, 0, offset)
        elif kernel == BcastKernel.NORMALIZE_COL:
            self._vu_mean(vu, 1, offset)
            self._vu_load_band(vu, 0, offset)
            self._vu_centre_and_scale(vu, 2, offset)
            self._vu_store_band(vu, 0, offset)
        elif kernel == BcastKernel.NORMALIZE_COL_TWO_TILES:
            self._vu_mean(vu, 2, offset)
            self._vu_load_band(vu, 0, offset)
            self._vu_centre_and_scale(vu, 3, offset)
            self._vu_store_band(vu, 0, offset)
            # Both broadcasts are still live: the mean in LReg[7], the
            # inverse standard deviation in LReg[0].
            self._vu_load_band(vu, 1, offset)
            self._vu_binop(vu, MathOperation.SfpuElwsub, _SCRATCH)
            self._vu_binop(vu, MathOperation.SfpuElwmul, _BCAST)
            self._vu_store_band(vu, 1, offset)
        else:
            self._vu_load_band(vu, 0, offset)
            # Three registers are free beside the data, so the fourth
            # residual slot reloads LReg[0] once the first add has read it.
            residual = (_BCAST, _TMP, _SCRATCH, _BCAST)
            for k, (lreg, column) in enumerate(zip(residual, _BAND_OFFSETS)):
                vu.sfpload(lreg, Mod0.SRCB, self._address(1, offset + column))
                if k == 2:
                    vu.sfpmad(_ONE, _DATA[0], _BCAST, _DATA[0], MadMod1(0))
            for data, lreg in zip(_DATA[1:], residual[1:]):
                vu.sfpmad(_ONE, data, lreg, data, MadMod1(0))
            self._vu_mean(vu, 2, offset)
            self._vu_centre_and_scale(vu, 3, offset)
            self._vu_store_band(vu, 0, offset)

    # ------------------------------------------------------------------
    # Simplified: the same values on whole tiles in torch
    # ------------------------------------------------------------------

    def _simplified(
        self, tiles: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> List[torch.Tensor]:
        rows = [self._tile_rows(tile) for tile in tiles]
        kernel = self.kernel
        written = {}
        if kernel in _BINOP_KERNELS:
            if kernel == BcastKernel.COL_BAND:
                data_rows = slice(
                    self.data_band * _BAND, self.data_band * _BAND + _BAND
                )
                bcast_rows = slice(
                    self.bcast_band * _BAND, self.bcast_band * _BAND + _BAND
                )
            else:
                end = _FACE if kernel == BcastKernel.COL_ROWS_0_15 else _TILE_ROWS
                data_rows = bcast_rows = slice(0, end)
            result = rows[0].clone()
            result[data_rows] = self._binop(
                self.binop, rows[0][data_rows], rows[1][bcast_rows, :1]
            )
            written[0] = (result, data_rows)
        else:
            stats = {
                BcastKernel.NORMALIZE_COL: (1, 2),
                BcastKernel.NORMALIZE_COL_TWO_TILES: (2, 3),
                BcastKernel.RESIDUAL_NORMALIZE_COL: (2, 3),
                BcastKernel.NORMALIZE_SCALAR: (1, 2),
            }[kernel]
            if kernel == BcastKernel.NORMALIZE_SCALAR:
                mean, inv_std = (rows[k][:1, :1] for k in stats)
            else:
                mean, inv_std = (rows[k][:, :1] for k in stats)
            outputs = [0, 1] if kernel == BcastKernel.NORMALIZE_COL_TWO_TILES else [0]
            for k in outputs:
                x = rows[k]
                if kernel == BcastKernel.RESIDUAL_NORMALIZE_COL:
                    x = self._binop(MathOperation.SfpuElwadd, x, rows[1])
                x = self._binop(MathOperation.SfpuElwsub, x, mean)
                written[k] = (
                    self._binop(MathOperation.SfpuElwmul, x, inv_std),
                    slice(None),
                )
        out = list(tiles)
        for k, (result, data_rows) in written.items():
            stored = rows[k].clone()
            stored[data_rows] = _store_rule(result[data_rows], dest_format)
            out[k] = self._from_rows(stored, tiles[k].dtype)
        return out

    @staticmethod
    def _binop(op: MathOperation, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """One SFPMAD of `x` and the broadcast `y`."""
        y = y.expand_as(x)
        if op == MathOperation.SfpuElwmul:
            return _mad(x, y, torch.zeros_like(x))
        if op == MathOperation.SfpuElwsub:
            return _mad(1.0, x, -y)
        return _mad(1.0, x, y)

    @staticmethod
    def _tile_rows(tile: torch.Tensor) -> torch.Tensor:
        """A tilized Dest tile as [row, column], float64."""
        faces = tile.to(torch.float64).reshape(2, 2, _FACE, _FACE)
        return faces.permute(0, 2, 1, 3).reshape(_TILE_ROWS, _TILE_ROWS)

    @staticmethod
    def _from_rows(rows: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        faces = rows.reshape(2, _FACE, 2, _FACE).permute(0, 2, 1, 3)
        return faces.reshape(-1).to(dtype)


# The parked scalar, programmable constant LReg[14].
_PARKED = 14
# Dest address units of one SFPU vector, and the vectors of a face.
_VECTOR_STRIDE = 2
_FACE_VECTORS = 8
# The Dest address offset of each face a vector mode runs, within a tile.
_SCALAR_FACES: Dict[VectorMode, Tuple[int, ...]] = {
    VectorMode.RC: (0, _FACE, 2 * _FACE, 3 * _FACE),
    VectorMode.R: (0, _FACE),
    VectorMode.C: (0, 2 * _FACE),
}


@dataclass(frozen=True)
class SfpuMulBcastScalar:
    """``_sfpu_bcast_scalar_load_`` of Dest tile `scalar_tile`, then
    ``_calculate_mul_bcast_scalar_<iterations>`` on each of `data_tiles` in
    place, from ``ckernel_sfpu_bcast_scalar.h``.

    The load parks element [0, 0] in every lane of LReg[14] through the column
    broadcast, which copies it bit for bit, so -0.0 and a NaN reach the
    multiply as they are. The multiply is one SFPMUL with a zero addend,
    rounded once to fp32, so a zero product is +0.0. It runs the faces
    `vector_mode` names and the first `iterations` vectors of each, where
    vector k is face rows 4 * (k // 2) to + 3 on the even or odd columns.
    Every other datum keeps its bits. `apply_block` returns every tile of the
    run, as Dest holds them after. The kernel is fp32 Dest only.
    """

    scalar_tile: int
    data_tiles: Tuple[int, ...]
    iterations: int = _FACE_VECTORS
    vector_mode: VectorMode = VectorMode.RC

    def __post_init__(self) -> None:
        if not 1 <= self.iterations <= _FACE_VECTORS:
            raise ValueError(
                f"the scalar multiply runs 1 to {_FACE_VECTORS} vectors per face, "
                f"got {self.iterations}"
            )
        if self.vector_mode not in _SCALAR_FACES:
            raise ValueError(
                f"the scalar multiply runs under RC, R or C, got {self.vector_mode.name}"
            )
        if not self.data_tiles:
            raise ValueError("the scalar multiply needs a data tile")

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Every tile at once, as the scalar outlives each multiply."""
        needed = max(self.scalar_tile, *self.data_tiles) + 1
        if tiles < needed:
            raise ValueError(
                f"the scalar multiply reads Dest tiles up to {needed - 1}, "
                f"got {tiles} tiles"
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
        """The Dest tiles holding `tiles` in `dest_format`, once the kernel
        has run."""
        if dest_format != DataFormat.Float32:
            raise ValueError(
                f"the scalar multiply is fp32 Dest only, got {dest_format}"
            )
        self.block_tiles(len(tiles), dest_format)
        _check_32x32(geometry, "the SFPU scalar multiply")
        if model == SfpuModel.Simplified:
            return self._simplified(tiles)
        return self._granular(blocks, tiles, dest_format)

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
        for k, tile in enumerate(tiles):
            dst.write_values(tile, dest_format, row=k * _DEST_TILE_ROWS)
        # Row 0 of LReg[0] is element [0, 0] in every column once broadcast,
        # and SFPCONFIG takes row 0 into every lane of LReg[14].
        vu.sfpload(0, Mod0.SRCB, SfpuBinaryBcast._address(self.scalar_tile, 0))
        SfpuBinaryBcast._fold(vu, 0)
        vu.sfpconfig(0, _PARKED, ConfigMod1(0))
        for tile in self.data_tiles:
            for face in _SCALAR_FACES[self.vector_mode]:
                for group in range(0, self.iterations, _BAND):
                    vectors = range(group, min(group + _BAND, self.iterations))
                    addresses = [
                        SfpuBinaryBcast._address(tile, face + k * _VECTOR_STRIDE)
                        for k in vectors
                    ]
                    for lreg, address in enumerate(addresses):
                        vu.sfpload(lreg, Mod0.SRCB, address)
                    for lreg in range(len(addresses)):
                        vu.sfpmad(lreg, _PARKED, _ZERO, lreg, MadMod1(0))
                    for lreg, address in enumerate(addresses):
                        vu.sfpstore(lreg, Mod0.SRCB, address)
        return [_read_dest_tile(dst, dest_format, k) for k in range(len(tiles))]

    def _touched(self) -> torch.Tensor:
        """The datums the multiply writes, as [row, column] of a tile."""
        face = torch.zeros(_FACE, _FACE, dtype=torch.bool)
        for k in range(self.iterations):
            face[_BAND * (k // 2) : _BAND * (k // 2) + _BAND, k % 2 :: 2] = True
        touched = torch.zeros(_TILE_ROWS, _TILE_ROWS, dtype=torch.bool)
        for offset in _SCALAR_FACES[self.vector_mode]:
            index = offset // _FACE
            row, column = _FACE * (index // 2), _FACE * (index % 2)
            touched[row : row + _FACE, column : column + _FACE] = face
        return touched

    def _simplified(self, tiles: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        scalar = SfpuBinaryBcast._tile_rows(tiles[self.scalar_tile])[0, 0]
        touched = self._touched()
        out = list(tiles)
        for k in self.data_tiles:
            rows = SfpuBinaryBcast._tile_rows(tiles[k])
            product = _mad(rows, scalar.expand_as(rows), torch.zeros_like(rows))
            stored = torch.where(
                touched, _store_rule(product, DataFormat.Float32), rows
            )
            out[k] = SfpuBinaryBcast._from_rows(stored, tiles[k].dtype)
        return out


__all__ = ["SfpuBinaryBcast", "SfpuMulBcastScalar"]

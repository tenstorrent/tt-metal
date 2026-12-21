# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU reduce: ``calculate_reduce`` folding Dest along one axis with SUM,
AVG, MAX or MIN, as ``ckernel_sfpu_reduce.h`` runs it on Quasar.

The order of the fold is the kernel's, which decides how a float SUM rounds
and which NaN a MAX or MIN keeps, so both models follow it step by step.
``SfpuModel.Granular`` drives the Vector Unit through the kernel's
instructions, and ``SfpuModel.Simplified`` runs the same folds in torch on
every tile of a section at once.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, List, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import ReduceDimension, ReducePool

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    EnccMod1,
    IaddMod1,
    MadMod1,
    Mod0,
    MovMod1,
    SetccMod1,
    Shft2Mod1,
    ShftMod1,
    SwapMod1,
    VectorUnit,
)
from ..golden import SfpuModel
from .sfpu import (
    _DEST_TILE_ROWS,
    _ONE,
    _ZERO,
    _check_32x32,
    _flush,
    _read_dest_tile,
    _simplified_store,
    _to_fp32,
    harness_boot,
)

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

_FORMATS = frozenset({DataFormat.Float32, DataFormat.Float16_b, DataFormat.Int32})
_EXTREMA = (ReducePool.Max, ReducePool.Min)
# Tiles in one half of Dest, which a column reduce works through per section
# and a row reduce's whole block has to fit.
_SECTION_TILES_16_BIT = 8
_SECTION_TILES_32_BIT = 4
# Dest address offsets: a face is 16 rows, a load covers 4 of them on the even
# or the odd columns, and the bottom faces sit one face pair below the top.
_FACE = 16
_FACE_PAIR = 2 * _FACE
_ROWS_PER_LOAD = 4
_EVEN, _ODD = 0, 2
# The column registers' four groups: both parities of the two top faces.
_COL_GROUPS = (_EVEN, _ODD, _FACE + _EVEN, _FACE + _ODD)
_COL_EXTENT = 32
_LANES_PER_ROW = 8
# The row reduce's registers.
_ACC, _ROT, _RECIP = 4, 5, 6
# bfloat16 1/32, the column AVG's SFPMULI immediate.
_RECIP_COL_EXTENT_FP16B = 0x3D00
_AVG_SHIFT_IMM12 = -5 & 0xFFF


def _wrap_int32(values: torch.Tensor) -> torch.Tensor:
    """An integer as a 32-bit two's complement register keeps it."""
    return torch.remainder(values + 2.0**31, 2.0**32) - 2.0**31


Pair = Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class SfpuReduce:
    """``calculate_reduce`` of `pool` along `dim`.

    A column reduce folds each tile's 32 rows onto its row 0, one tile at a
    time. A row reduce folds each row of a block `block_ct_dim` tiles wide
    onto column 0 of the row's first tile, so the whole block sits in Dest at
    once. Either way the kernel stores partial results beside the answer,
    which this models too: rows 1 to 3 of the top faces for a column reduce,
    the even columns of the left face for a row reduce. Everything else keeps
    its input.

    Float SUM and AVG round each add to fp32, and a 16-bit Dest truncates the
    stored result. MAX and MIN are SFPSWAPs, which never move a NaN and treat
    -0 as +0, so a NaN reaches the result only as the first operand of the
    fold. Int32 SUM and AVG wrap, and the Int32 column AVG divides by 32
    rounding toward zero. There is no Int32 row AVG.
    """

    dim: ReduceDimension
    pool: ReducePool
    block_ct_dim: int = 1

    def __post_init__(self) -> None:
        if self.dim not in (ReduceDimension.Column, ReduceDimension.Row):
            raise ValueError(f"an SFPU reduce along {self.dim} is not modelled")
        if self.block_ct_dim < 1:
            raise ValueError(f"block_ct_dim must be positive, got {self.block_ct_dim}")
        if self.dim == ReduceDimension.Column and self.block_ct_dim != 1:
            raise ValueError("a column reduce works one tile at a time")

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """Tiles in Dest at once: a section for a column reduce, the whole
        block for a row reduce."""
        section = (
            _SECTION_TILES_32_BIT
            if dest_format in (DataFormat.Float32, DataFormat.Int32)
            else _SECTION_TILES_16_BIT
        )
        if self.dim == ReduceDimension.Column:
            return min(tiles, section)
        if tiles % self.block_ct_dim:
            raise ValueError(
                f"{tiles} tiles are not whole rows of {self.block_ct_dim} tiles"
            )
        if tiles > section:
            raise ValueError(
                f"a row reduce block of {tiles} tiles does not fit Dest's " f"{section}"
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
        """The Dest tiles holding `tiles` in `dest_format`, once the reduce has
        run on them."""
        if dest_format not in _FORMATS:
            raise ValueError(f"an SFPU reduce on a {dest_format} Dest is not modelled")
        is_int = dest_format == DataFormat.Int32
        if (
            is_int
            and self.pool == ReducePool.Average
            and self.dim == ReduceDimension.Row
        ):
            raise ValueError("the kernel has no Int32 row AVG")
        _check_32x32(geometry, "the SFPU reduce")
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
        is_int = dest_format == DataFormat.Int32
        mode = Mod0.INT32 if is_int else Mod0.SRCB
        if self.dim == ReduceDimension.Column:
            base = torch.arange(len(tiles)) * _DEST_TILE_ROWS
        else:
            rows = len(tiles) // self.block_ct_dim
            row_base = torch.arange(rows) * self.block_ct_dim * _DEST_TILE_ROWS
            quad = torch.tensor(
                [
                    pair * _FACE_PAIR + quad * _ROWS_PER_LOAD
                    for pair in range(2)
                    for quad in range(_FACE // _ROWS_PER_LOAD)
                ]
            )
            base = (row_base.reshape(-1, 1) + quad).reshape(-1)
        vu = blocks.sfpu_vector_unit(dst, base.numel())
        harness_boot(vu)
        combine = self._vu_combine(vu, is_int)
        if self.dim == ReduceDimension.Column:
            self._vu_column(vu, mode, base, combine, is_int)
        else:
            self._vu_row(vu, mode, base, combine)
        return [_read_dest_tile(dst, dest_format, tile) for tile in range(len(tiles))]

    def _vu_combine(self, vu: VectorUnit, is_int: bool) -> Callable[[int, int], None]:
        """``reduce_combine``: fold LReg `src` into LReg `dst`."""
        swap_imm12 = 0 if is_int else 1

        def combine(dst: int, src: int) -> None:
            if self.pool == ReducePool.Max:
                vu.sfpswap(swap_imm12, dst, src, SwapMod1.VEC_MIN_MAX)
            elif self.pool == ReducePool.Min:
                vu.sfpswap(swap_imm12, src, dst, SwapMod1.VEC_MIN_MAX)
            elif is_int:
                vu.sfpiadd(0, src, dst, IaddMod1.CC_NONE)
            else:
                vu.sfpadd(dst, _ONE, src, dst, MadMod1(0))

        return combine

    def _vu_column(
        self,
        vu: VectorUnit,
        mode: Mod0,
        base: torch.Tensor,
        combine: Callable[[int, int], None],
        is_int: bool,
    ) -> None:
        """``reduce_col_tile`` on every tile, one pass each. The kernel
        issues each face's loads early, into registers the folds before them
        have freed, which leaves the values the same."""

        def load_face(first: int, address: int) -> None:
            for k in range(4):
                vu.sfpload(first + k, mode, base + address + k * _ROWS_PER_LOAD)

        # Top face g folds in LReg g..g+3 down to LReg g.
        for group, address in enumerate(_COL_GROUPS):
            load_face(group, address)
            combine(group + 2, group + 3)
            combine(group + 1, group + 2)
            combine(group, group + 1)
        # Each bottom face folds in LReg 4..7 and then into its group.
        for group, address in enumerate(_COL_GROUPS):
            load_face(4, address + _FACE_PAIR)
            combine(6, 7)
            combine(5, 6)
            combine(4, 5)
            combine(group, 4)
        vu.sfptransp()
        combine(2, 3)
        combine(1, 2)
        combine(0, 1)
        if self.pool == ReducePool.Average:
            if is_int:
                self._vu_int_average(vu)
            else:
                vu.sfpmuli(_RECIP_COL_EXTENT_FP16B, 0)
        vu.sfptransp()
        for group, address in enumerate(_COL_GROUPS):
            vu.sfpstore(group, mode, base + address)

    @staticmethod
    def _vu_int_average(vu: VectorUnit) -> None:
        """``reduce_int_average_col``: LReg 0 shifted right by 5 as a
        magnitude, with its sign put back. LReg 1 keeps the total."""
        negate = IaddMod1.ARG_2SCOMP_LREG_DST | IaddMod1.CC_NONE
        vu.sfpmov(0, 1, MovMod1(0))
        vu.sfpsetcc(0, 0, SetccMod1.LREG_LT0)
        vu.sfpiadd(0, _ZERO, 0, negate)
        vu.sfpencc(0, EnccMod1(0))
        vu.sfpshft(_AVG_SHIFT_IMM12, 0, 0, ShftMod1.ARG_IMM)
        vu.sfpsetcc(0, 1, SetccMod1.LREG_LT0)
        vu.sfpiadd(0, _ZERO, 0, negate)
        vu.sfpencc(0, EnccMod1(0))

    def _vu_row(
        self,
        vu: VectorUnit,
        mode: Mod0,
        base: torch.Tensor,
        combine: Callable[[int, int], None],
    ) -> None:
        """``reduce_row_block``, one pass per four rows of a face pair. The
        tiles of a row go through the accumulator left to right."""
        if self.pool == ReducePool.Average:
            columns = self.block_ct_dim * _COL_EXTENT
            vu.sfploadi(_RECIP, torch.tensor(1.0 / columns, dtype=torch.float32).item())
        for ct in range(self.block_ct_dim):
            tile = base + ct * _DEST_TILE_ROWS
            for vd, address in enumerate((_EVEN, _ODD, _FACE + _EVEN, _FACE + _ODD)):
                vu.sfpload(vd, mode, tile + address)
            combine(0, 1)
            combine(2, 3)
            combine(0, 2)
            if ct == 0:
                vu.sfpmov(0, _ACC, MovMod1(0))
            else:
                combine(_ACC, 0)
        distance = _LANES_PER_ROW // 2
        while distance:
            vu.sfpmov(_ACC, _ROT, MovMod1(0))
            for _ in range(distance):
                vu.sfpshft2(0, _ROT, _ROT, Shft2Mod1.SUBVEC_SHFLROR1)
            combine(_ACC, _ROT)
            distance //= 2
        if self.pool == ReducePool.Average:
            vu.sfpmul(_ACC, _RECIP, _ZERO, _ACC, MadMod1(0))
        vu.sfpstore(_ACC, mode, base + _EVEN)

    # ------------------------------------------------------------------
    # Simplified: the same folds in torch
    # ------------------------------------------------------------------

    def _combine(self, is_int: bool) -> Callable[[torch.Tensor, torch.Tensor], Pair]:
        """``reduce_combine`` on values: the new dst and src. A SUM leaves src
        alone, and a MAX or MIN swaps the loser into it."""

        def combine(dst: torch.Tensor, src: torch.Tensor) -> Pair:
            if self.pool in _EXTREMA:
                if self.pool == ReducePool.Max:
                    swap = dst < src
                else:
                    swap = src < dst
                return torch.where(swap, src, dst), torch.where(swap, dst, src)
            if is_int:
                return _wrap_int32(dst + src), src
            return _to_fp32(_flush(dst) + _flush(src)), src

        return combine

    @staticmethod
    def _chain(combine: Callable, regs: List[torch.Tensor], into: int) -> None:
        """Fold regs[into..into + 3] down to regs[into], last pair first."""
        for k in (2, 1, 0):
            regs[into + k], regs[into + k + 1] = combine(
                regs[into + k], regs[into + k + 1]
            )

    def _simplified(
        self, tiles: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> List[torch.Tensor]:
        is_int = dest_format == DataFormat.Int32
        combine = self._combine(is_int)
        # [tile, face, row, column]
        x = torch.stack([t.to(torch.float64).reshape(4, _FACE, _FACE) for t in tiles])
        out = x.clone()
        if self.dim == ReduceDimension.Column:
            self._simplified_column(x, out, combine, is_int)
        else:
            self._simplified_row(x, out, combine)
        if is_int:
            # A wrapped sum can be -2**31, which a two's complement Dest holds.
            return [tile.reshape(-1).to(torch.int32) for tile in out]
        return [_simplified_store(tile.reshape(-1), dest_format) for tile in out]

    def _simplified_column(
        self, x: torch.Tensor, out: torch.Tensor, combine: Callable, is_int: bool
    ) -> None:
        partials = []
        for group in range(4):
            face, parity = divmod(group, 2)
            folded = []
            for half in (face, face + 2):
                columns = x[:, half, :, parity::2]
                regs = [columns[:, 4 * k : 4 * k + 4] for k in range(4)]
                self._chain(combine, regs, 0)
                folded.append(regs[0])
            partials.append(combine(folded[0], folded[1])[0])
        # After SFPTRANSP, register b holds quarter b of every group.
        stacked = torch.stack(partials, dim=1)
        regs = [stacked[:, :, b] for b in range(4)]
        self._chain(combine, regs, 0)
        if self.pool == ReducePool.Average:
            if is_int:
                regs[1] = regs[0]
                regs[0] = torch.div(regs[0], _COL_EXTENT, rounding_mode="trunc")
            else:
                regs[0] = _to_fp32(_flush(regs[0]) * (1.0 / _COL_EXTENT))
        for group in range(4):
            face, parity = divmod(group, 2)
            for b in range(4):
                out[:, face, b, parity::2] = self._stored(regs[b][:, group], is_int)

    def _simplified_row(
        self, x: torch.Tensor, out: torch.Tensor, combine: Callable
    ) -> None:
        rows = x.shape[0] // self.block_ct_dim
        # [tile row, tile, face pair, left or right face, row of a face, column]
        faces = x.reshape(rows, self.block_ct_dim, 2, 2, _FACE, _FACE)
        l0, l1 = faces[:, :, :, 0, :, 0::2], faces[:, :, :, 0, :, 1::2]
        l2, l3 = faces[:, :, :, 1, :, 0::2], faces[:, :, :, 1, :, 1::2]
        l0, _ = combine(l0, l1)
        l2, _ = combine(l2, l3)
        lanes, _ = combine(l0, l2)
        acc = lanes[:, 0]
        for ct in range(1, self.block_ct_dim):
            acc, _ = combine(acc, lanes[:, ct])
        distance = _LANES_PER_ROW // 2
        while distance:
            acc, _ = combine(acc, torch.roll(acc, shifts=distance, dims=-1))
            distance //= 2
        if self.pool == ReducePool.Average:
            columns = self.block_ct_dim * _COL_EXTENT
            recip = torch.tensor(1.0 / columns, dtype=torch.float32).item()
            acc = _to_fp32(_flush(acc) * recip + 0.0)
        first = torch.arange(rows) * self.block_ct_dim
        for pair in range(2):
            out[first, 2 * pair, :, 0::2] = self._stored(acc[:, pair], False)

    @staticmethod
    def _stored(values: torch.Tensor, is_int: bool) -> torch.Tensor:
        """A float below the normal range stores as a zero of its sign."""
        return values if is_int else _flush(values)


__all__ = ["SfpuReduce"]

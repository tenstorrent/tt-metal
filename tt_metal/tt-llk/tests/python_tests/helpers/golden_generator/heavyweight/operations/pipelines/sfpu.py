# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""SFPU: an op on each tile in Dest, between the copy into Dest and the pack.

Each op is a transcription of a kernel's SFPU instructions. With
``SfpuModel.Granular`` it drives the Vector Unit of the data-transfer blocks
one instruction at a time, over a Dst of 16-bit cells. With
``SfpuModel.Simplified`` it computes the same result on the Dest values with
torch, which is faster but checks nothing about the instructions.
"""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional, Sequence, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict
from helpers.tile_constants import MAX_FACE_R_DIM

from ...data_transfer_blocks.data_transfer_blocks import (
    DEST_32_BIT_FORMATS,
    saturate_to_integer,
)
from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.storage import INT_FORMAT_RANGE
from ...data_transfer_blocks.units.sfpu import (
    AbsMod1,
    CastMod1,
    ConfigMod1,
    EnccMod1,
    GtMod1,
    LoadImmMod0,
    Mod0,
    MovMod1,
    NonlinearMod1,
    RoundingMode,
    StochRndMod1,
    VectorUnit,
)
from ..chain import Chain, Dest, In, Out, Reg, Registers, Slot, Step
from ..golden import FoldLayout, Golden, OpConfig, SfpuModel

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks
    from ..arch import Arch


_FLOAT_FORMATS = frozenset({DataFormat.Float32, DataFormat.Float16_b})
_INT_FORMATS = frozenset(
    {
        DataFormat.Int32,
        DataFormat.Int16,
        DataFormat.UInt16,
        DataFormat.Int8,
        DataFormat.UInt8,
    }
)
_UNSIGNED = frozenset({DataFormat.UInt16, DataFormat.UInt8})
_EIGHT_BIT = frozenset({DataFormat.Int8, DataFormat.UInt8})

# The pairs the test kernel copies without an SFPU pass, by is_unary_sfpu_no_op
# in quasar_test_common.h.
_NO_SFPU_PASS = frozenset(
    {
        (DataFormat.Float16_b, DataFormat.Float32),
        (DataFormat.Float32, DataFormat.Float16_b),
    }
)

# Dest rows one loop pass covers, which ADDR_MOD_6 advances by. Eight passes
# take a 16-row face, alternating between its even and odd columns.
_SFP_ROWS = 2
_PASSES_PER_FACE = MAX_FACE_R_DIM // _SFP_ROWS

# LReg numbers.
_L0, _L1, _L2, _L3, _ZERO, _PRGM0 = 0, 1, 2, 3, 9, 12

# The load and store modes of the formats each has one for.
_MEMORY_MODE = {
    DataFormat.Float32: Mod0.FP32,
    DataFormat.Float16_b: Mod0.BF16,
    DataFormat.Int32: Mod0.INT32,
    DataFormat.Int16: Mod0.INT16,
    DataFormat.UInt16: Mod0.UINT16,
    DataFormat.Int8: Mod0.INT8,
    DataFormat.UInt8: Mod0.UINT8,
}

_FLOAT_TO_INT_ROUND = {
    DataFormat.Int8: StochRndMod1.FP32_TO_INT8,
    DataFormat.UInt8: StochRndMod1.FP32_TO_UINT8,
    DataFormat.Int16: StochRndMod1.FP32_TO_INT16,
    DataFormat.UInt16: StochRndMod1.FP32_TO_UINT16,
}


def harness_boot(vu: VectorUnit) -> None:
    """The SFPU part of the test harness's boot.h, which every kernel runs
    after: lanes follow their flags, all of which are set."""
    vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
    vu.sfpconfig(0, 11, ConfigMod1.IMM16_IS_VALUE)


@dataclass(frozen=True)
class Typecast:
    """``calculate_typecast<src_format, dst_format>``, one Dest tile at a time.

    `src_format` is what the kernel loads Dest as, and `dst_format` what it
    converts to. Float16 is not modelled, as the kernel does not handle it.
    """

    src_format: DataFormat
    dst_format: DataFormat

    def __post_init__(self) -> None:
        for name, fmt in (("src", self.src_format), ("dst", self.dst_format)):
            if fmt not in _FLOAT_FORMATS | _INT_FORMATS:
                raise ValueError(f"a typecast with a {fmt} {name} is not modelled")

    @property
    def runs_on_sfpu(self) -> bool:
        """Whether the kernel runs the SFPU at all, rather than a plain copy."""
        return (self.src_format, self.dst_format) not in _NO_SFPU_PASS

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """What Dest holds for the pack, once the cast has run on a Dest
        holding `dest_format`.

        A 32-bit Dest takes a Float16_b result as fp32 and an 8-bit result as a
        whole Int32 word. Every other result is stored in its own format.
        """
        if not self.runs_on_sfpu:
            return dest_format
        if dest_format in DEST_32_BIT_FORMATS:
            if self.dst_format == DataFormat.Float16_b:
                return DataFormat.Float32
            if self.dst_format in _EIGHT_BIT:
                return DataFormat.Int32
        return self.dst_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The cast on one Dest tile holding `dest_format`, as the new Dest."""
        if not self.runs_on_sfpu:
            return dest_values
        if dest_values.is_floating_point() != (self.src_format in _FLOAT_FORMATS):
            raise ValueError(
                f"a typecast from {self.src_format} cannot load a Dest holding "
                f"{dest_format}"
            )
        if model == SfpuModel.Simplified:
            return self._simplified(dest_values, dest_format)
        return self._granular(blocks, dest_values, dest_format, geometry)

    # ------------------------------------------------------------------
    # Granular: the kernel's instructions
    # ------------------------------------------------------------------

    def _granular(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
    ) -> torch.Tensor:
        if geometry.face_r_dim != MAX_FACE_R_DIM:
            raise ValueError(
                f"the SFPU typecast is modelled on {MAX_FACE_R_DIM}-row faces, "
                f"got face_r_dim={geometry.face_r_dim}"
            )
        dst = blocks.sfpu_dst()
        dst.write_values(dest_values, dest_format)
        # Every pass of the loop body reloads its LRegs and leaves the flags
        # all set, so the passes can run side by side.
        passes = geometry.num_faces * _PASSES_PER_FACE
        vu = blocks.sfpu_vector_unit(dst, passes)
        harness_boot(vu)
        self._init(vu)
        # Face f, pass i is at row f * 16 + 2 * i.
        addr = torch.arange(passes) * _SFP_ROWS
        self._loop_body(vu, dest_format in DEST_32_BIT_FORMATS, addr)
        after = self.dest_format_after(dest_format)
        return dst.read_values(
            after,
            dest_values.numel(),
            # The kernel stores an Int8 into a 32-bit Dest sign-magnitude.
            sign_magnitude=after == DataFormat.Int32 and self.dst_format in _EIGHT_BIT,
        )

    @staticmethod
    def _init(vu: VectorUnit) -> None:
        """The SFPU config reset, then init_typecast's vConstFloatPrgm0 = 32767.5."""
        vu.sfpconfig(0, 15, ConfigMod1.IMM16_IS_VALUE)
        vu.sfpconfig(0, 11, ConfigMod1.IMM16_IS_VALUE)
        vu.sfploadi(_L0, LoadImmMod0.USHORT, 0xFF00)
        vu.sfploadi(_L0, LoadImmMod0.UPPER, 0x46FF)
        vu.sfpconfig(0, _PRGM0, 0)

    @staticmethod
    def _load(vu: VectorUnit, vd: int, fmt: DataFormat, wide: bool, addr) -> None:
        """_typecast_load_: a float as fp32, an integer as sign-magnitude."""
        if wide and fmt == DataFormat.Float16_b:
            vu.sfpload(vd, Mod0.FP32, addr)
            return
        vu.sfpload(vd, _MEMORY_MODE[fmt], addr)
        if fmt == DataFormat.Int32:
            vu.sfpcast(vd, vd, CastMod1.INT32_TO_SM32)

    @staticmethod
    def _store(vu: VectorUnit, vd: int, fmt: DataFormat, wide: bool, addr) -> None:
        """_typecast_store_: Int32 as two's complement, and in a 32-bit Dest a
        Float16_b as fp32 and an 8-bit integer as a whole word."""
        if wide and fmt == DataFormat.Float16_b:
            mode = Mod0.FP32
        elif wide and fmt in _EIGHT_BIT:
            mode = Mod0.INT32
        else:
            mode = _MEMORY_MODE[fmt]
        if fmt == DataFormat.Int32:
            vu.sfpcast(vd, vd, CastMod1.SM32_TO_INT32)
        vu.sfpstore(vd, mode, addr)

    def _loop_body(self, vu: VectorUnit, wide: bool, addr: torch.Tensor) -> None:
        """_calculate_typecast_arith_sfp_rows_, as the compiler emits it."""
        src, dst = self.src_format, self.dst_format
        src_float, dst_float = src in _FLOAT_FORMATS, dst in _FLOAT_FORMATS
        nearest = RoundingMode.NEAREST
        if src_float and dst == DataFormat.Int32 and src == DataFormat.Float32:
            # Below 32767.5 the int16 conversion replaces SFPCAST, which keeps
            # only 8 fraction bits.
            self._load(vu, _L1, src, wide, addr)
            vu.sfpcast(_L1, _L0, CastMod1.FP32_TO_SM32_RNE)
            vu.sfpabs(_L1, _L2, AbsMod1.FLOAT)
            vu.sfpmov(_PRGM0, _L3, MovMod1.ALL_LANES_ENABLED)
            vu.sfpgt(True, _L2, _L3, GtMod1.SET_CC)
            vu.sfpstochrnd(nearest, 0, _ZERO, _L1, _L0, StochRndMod1.FP32_TO_INT16)
            vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
            self._store(vu, _L0, dst, wide, addr)
            return
        self._load(vu, _L0, src, wide, addr)
        if src_float and dst_float:
            vu.sfpstochrnd(nearest, 0, _ZERO, _L0, _L0, StochRndMod1.FP32_TO_FP16B)
        elif src_float:
            if dst in _UNSIGNED:
                vu.sfpnonlinear(_L0, _L0, NonlinearMod1.RELU)
            if dst == DataFormat.Int32:
                vu.sfpcast(_L0, _L0, CastMod1.FP32_TO_SM32_RNE)
            else:
                vu.sfpstochrnd(nearest, 0, _ZERO, _L0, _L0, _FLOAT_TO_INT_ROUND[dst])
        elif dst_float:
            vu.sfpcast(_L0, _L0, CastMod1.SM32_TO_FP32_RNE)
            if dst == DataFormat.Float16_b:
                vu.sfpstochrnd(nearest, 0, _ZERO, _L0, _L0, StochRndMod1.FP32_TO_FP16B)
        else:
            if dst in _UNSIGNED and src not in _UNSIGNED:
                # The kernel's v_if(value < 0), which sets those lanes to 0.
                vu.sfpgt(False, _L0, _ZERO, GtMod1.SET_CC)
                vu.sfpmov(_ZERO, _L0, 0)
                vu.sfpencc(3, EnccMod1.EI | EnccMod1.RI)
            if dst in _EIGHT_BIT:
                narrow = (
                    StochRndMod1.INT32_TO_UINT8
                    if dst in _UNSIGNED
                    else StochRndMod1.INT32_TO_INT8
                )
                vu.sfpstochrnd(nearest, 0, _ZERO, _L0, _L0, narrow, use_imm5=True)
        self._store(vu, _L0, dst, wide, addr)

    # ------------------------------------------------------------------
    # Simplified: the result straight on the Dest values
    # ------------------------------------------------------------------

    def _simplified(
        self, dest_values: torch.Tensor, dest_format: DataFormat
    ) -> torch.Tensor:
        """The cast as one torch expression per step, no Dst and no LRegs.

        Every float to integer conversion rounds to nearest even and saturates
        to the sign-magnitude range, so Int8 holds [-127, 127].
        """
        src_float = self.src_format in _FLOAT_FORMATS
        dst_float = self.dst_format in _FLOAT_FORMATS
        if src_float:
            values = dest_values.to(torch.float32)
        else:
            values = dest_values.to(torch.int64)
        if src_float and not dst_float:
            if self.dst_format in _UNSIGNED:
                values = torch.clamp(values, min=0)
            # torch.round takes a tie to the even integer.
            values = torch.round(values.to(torch.float64))
            values = saturate_to_integer(values, torch.int64, self.dst_format)
        elif dst_float and not src_float:
            values = values.to(torch.float64).to(torch.float32)
        elif not dst_float:
            if self.dst_format in _UNSIGNED and self.src_format not in _UNSIGNED:
                values = torch.clamp(values, min=0)
            if self.dst_format in _EIGHT_BIT:
                values = saturate_to_integer(values, torch.int64, self.dst_format)
        if self.dst_format == DataFormat.Float16_b:
            values = values.to(torch.bfloat16).to(torch.float32)
        return _simplified_store(values, self.dest_format_after(dest_format))


def _simplified_store(values: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
    """The values as a Dest holding `dest_format` keeps them.

    A Float16_b keeps the top 16 bits of an fp32, which truncates. An integer
    that does not fit is refused, as the kernels never store one.
    """
    if dest_format == DataFormat.Float32:
        return values.to(torch.float32)
    if dest_format == DataFormat.Float16_b:
        bits = values.to(torch.float32).contiguous().view(torch.int32)
        return (bits & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
    low, high = INT_FORMAT_RANGE[dest_format]
    if bool(((values < low) | (values > high)).any()):
        raise ValueError(
            f"a store into a {dest_format} Dest of a value outside "
            f"[{low}, {high}] is not modelled by SfpuModel.Simplified. Use "
            f"SfpuModel.Granular."
        )
    return values.to(format_dict[dest_format])


#: An op `SfpuGolden` runs on each tile in Dest.
SfpuOp = Union[Typecast]


class SfpuGolden(Golden):
    """An SFPU op on each tile, between the copy into Dest and the pack, as
    the SFPU test kernels run it."""

    op_name = "sfpu"

    def __init__(
        self,
        op: SfpuOp,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        unpack_to_dest: bool = True,
    ):
        """`op` runs on every tile in Dest. `unpack_to_dest` is the harness's
        flag: True unpacks each tile straight to Dest, and False unpacks it to
        SrcA and MOVs it to Dest, as the kernel's A2D datacopy does."""
        super().__init__(arch, blocks)
        self.op = op
        self.unpack_to_dest = unpack_to_dest

    def output_tile_count(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> int:
        """One output tile per input tile."""
        if layout.num_tiles_per_output != 1:
            raise ValueError(
                f"{type(self).__name__} runs on each tile on its own, so "
                f"num_tiles_per_output must be 1, got {layout.num_tiles_per_output}"
            )
        return super().output_tile_count(layout, operand_tiles)

    def build_chain(self, cfg: OpConfig) -> Chain:
        # The packer reads what the op leaves in Dest.
        pack_cfg = replace(cfg, dest_format=self.op.dest_format_after(cfg.dest_format))
        chain = Chain()
        for tile in range(cfg.output_tiles):
            if self.unpack_to_dest:
                chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
            else:
                chain.then(self.l1_to_srcA(cfg, source=In(0, tile)))
                chain.then(
                    self.src_to_dest(
                        cfg,
                        lambda regs: regs[Reg.SRC_A],
                        into=Dest(tile),
                        mov=True,
                        name="datacopy",
                    )
                )
            if self.op.runs_on_sfpu:
                chain.then(self.sfpu_on_dest(cfg, Dest(tile)))
            chain.then(self.dest_to_l1(pack_cfg, into=Out(tile), source=Dest(tile)))
        return chain

    def sfpu_on_dest(self, cfg: OpConfig, slot: Slot) -> Step:
        """The op, in place on the Dest tile `slot`."""

        def run(regs: Registers) -> None:
            regs[slot] = self.op.apply(
                self.blocks,
                regs[slot],
                cfg.dest_format,
                cfg.geometry,
                cfg.sfpu_model,
            )

        return Step(
            f"{type(self.op).__name__.lower()}({slot})",
            run,
            reads=(slot,),
            writes=(slot,),
        )


__all__ = ["SfpuGolden", "SfpuOp", "Typecast", "harness_boot"]

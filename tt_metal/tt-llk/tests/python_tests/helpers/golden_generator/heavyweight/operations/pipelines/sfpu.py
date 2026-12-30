# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""SFPU: an op on each tile in Dest, between the copy into Dest and the pack,
or on each tile in SrcS, between the unpack to SrcS and the pack from it.

Each op is a transcription of a kernel's SFPU instructions. With
``SfpuModel.Granular`` it drives the Vector Unit of the data-transfer blocks
one instruction at a time. With ``SfpuModel.Simplified`` it computes the same
result on the Dest tile with torch, which is faster but checks nothing about
the instructions.
"""

import struct
from dataclasses import dataclass, replace
from typing import (
    TYPE_CHECKING,
    Callable,
    ClassVar,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathOperation, VectorMode, format_dict
from helpers.tile_constants import MAX_FACE_R_DIM

from ...data_transfer_blocks.data_transfer_blocks import (
    DEST_32_BIT_FORMATS,
    saturate_to_integer,
)
from ...data_transfer_blocks.l1_codec import datums_per_tile
from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.storage import INT_FORMAT_RANGE
from ...data_transfer_blocks.units.sfpu import (
    AbsMod1,
    CastMod1,
    ConfigMod1,
    Dst,
    EnccMod1,
    GtMod1,
    IaddMod1,
    MadMod1,
    Mod0,
    MovMod1,
    NonlinearMod1,
    RoundingMode,
    SetccMod1,
    SfpuReg,
    SrcSBank,
    StochRndMod1,
    VectorUnit,
    nonlinear_exp,
    nonlinear_recip,
    nonlinear_relu,
    to_fp16_toward_zero,
)
from ..chain import Chain, Dest, In, Out, Reg, Registers, Slot, SrcS, Step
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
_L0, _L1, _L2, _L3, _ZERO, _ONE, _PRGM0 = 0, 1, 2, 3, 9, 10, 12

# The SrcS pipeline's slots, by SrcsLayout in ckernel_sfpu_srcs.h. A slice of
# a tile is 8 rows, or 4 of a 32-bit format, and one SrcS bank holds three:
# the inputs in slots 0 and 1 and the output in slot 2.
_SRCS_OUT = SrcS(2)
_SRCS_SLICE_ROWS_16_BIT = 8
_SRCS_SLICE_ROWS_32_BIT = 4

# The load and store modes of the formats each has one for.
_MEMORY_MODE = {
    DataFormat.Float32: Mod0.FP32,
    DataFormat.Float16: Mod0.FP16,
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


def _config_reset(vu: VectorUnit) -> None:
    """The SFPU config reset an op's init starts with."""
    vu.sfpconfig(0, 15, ConfigMod1.IMM16_IS_VALUE)
    vu.sfpconfig(0, 11, ConfigMod1.IMM16_IS_VALUE)


def _start(
    blocks: "DataTransferBlocks",
    dest_values: torch.Tensor,
    dest_format: DataFormat,
    geometry: Geometry,
    name: str,
) -> Tuple[Dst, VectorUnit, torch.Tensor]:
    """A Dst holding the tile, a booted Vector Unit with one pass per two rows
    of it, and the Dest address of each pass.

    Face f, pass i is at row f * 16 + 2 * i. A kernel whose loop body reloads
    its LRegs every pass and leaves the flags as it found them runs all its
    passes side by side.
    """
    if geometry.face_r_dim != MAX_FACE_R_DIM:
        raise ValueError(
            f"the SFPU {name} is modelled on {MAX_FACE_R_DIM}-row faces, "
            f"got face_r_dim={geometry.face_r_dim}"
        )
    dst = blocks.sfpu_dst()
    dst.write_values(dest_values, dest_format)
    passes = geometry.num_faces * _PASSES_PER_FACE
    vu = blocks.sfpu_vector_unit(dst, passes)
    harness_boot(vu)
    return dst, vu, torch.arange(passes) * _SFP_ROWS


def _srcs_slice_rows(srcs_format: DataFormat) -> int:
    """The rows of one slice of a tile in SrcS."""
    if srcs_format in DEST_32_BIT_FORMATS:
        return _SRCS_SLICE_ROWS_32_BIT
    return _SRCS_SLICE_ROWS_16_BIT


def _start_srcs(
    blocks: "DataTransferBlocks",
    inputs: Sequence[torch.Tensor],
    srcs_format: DataFormat,
) -> Tuple[SrcSBank, VectorUnit, Callable[[SrcS], torch.Tensor]]:
    """A SrcS holding the input tiles in their slots, a booted Vector Unit
    with one pass per two rows of a slice, and the SrcS address of each pass
    in a slot.

    Slice s of a tile is in bank s, and its pass i is at row 2 * i of the
    slot, as the op's loop walks one slice.
    """
    slice_rows = _srcs_slice_rows(srcs_format)
    slices, remainder = divmod(inputs[0].numel(), slice_rows * SrcSBank.COLUMNS)
    if remainder:
        raise ValueError(
            f"{inputs[0].numel()} datums are not whole {slice_rows}-row SrcS slices"
        )
    srcs = blocks.sfpu_srcs(slices, srcs_format)
    for slot, values in enumerate(inputs):
        srcs.write_values(values, slot * slice_rows, slice_rows)
    passes_per_slice = slice_rows // _SFP_ROWS
    passes = slices * passes_per_slice
    vu = blocks.sfpu_vector_unit(blocks.sfpu_dst(), passes, srcs)
    harness_boot(vu)
    _config_reset(vu)
    step = (torch.arange(passes) % passes_per_slice) * _SFP_ROWS

    def addr(slot: SrcS) -> torch.Tensor:
        return slot.slot * slice_rows + step

    return srcs, vu, addr


def _read_srcs_out(srcs: SrcSBank) -> torch.Tensor:
    """The output slot of every slice, as one tile."""
    slice_rows = _srcs_slice_rows(srcs.format)
    return srcs.read_values(_SRCS_OUT.slot * slice_rows, slice_rows)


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
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, "typecast")
        self._init(vu)
        self._loop_body(vu, dest_format in DEST_32_BIT_FORMATS, addr)
        after = self.dest_format_after(dest_format)
        return dst.read_values(after, dest_values.numel())

    @staticmethod
    def _init(vu: VectorUnit) -> None:
        """The SFPU config reset, then init_typecast's vConstFloatPrgm0 = 32767.5."""
        _config_reset(vu)
        vu.sfploadi(_L0, 32767.5)
        vu.sfpconfig(0, _PRGM0, 0)

    @staticmethod
    def _load(vu: VectorUnit, vd: int, fmt: DataFormat, wide: bool, addr) -> None:
        """_typecast_load_: a float as fp32, and an Int32 converted to
        sign-magnitude, which only saturates -2**31."""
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
            vu.sfpgt(_L2, _L3, GtMod1.SET_CC)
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
                vu.sfpgt(_L0, _ZERO, GtMod1.SET_CC)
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


_FILL_INT_MODE = {
    DataFormat.Int32: Mod0.INT32,
    DataFormat.Int16: Mod0.INT16,
    DataFormat.Int8: Mod0.INT8,
    DataFormat.UInt8: Mod0.UINT8,
}


@dataclass(frozen=True)
class Fill:
    """``_calculate_fill_`` of a float, or with an `int_format`
    ``_calculate_fill_int_<int_format>`` of an integer, on one Dest tile.

    The float fill stores in mode SRCB, which takes the format Dest holds, and
    is modelled into a Float32 or Float16_b Dest. The integer fill stores in the mode of
    `int_format`, and below Int32 it loads only the low 16 bits of the value
    into an LReg that starts at 0.
    """

    value: Union[float, int]
    int_format: Optional[DataFormat] = None

    def __post_init__(self) -> None:
        if self.int_format is None:
            return
        if self.int_format not in _FILL_INT_MODE:
            raise ValueError(f"an integer fill of {self.int_format} is not modelled")
        if not isinstance(self.value, int):
            raise ValueError(f"an integer fill takes an int, got {self.value!r}")

    @property
    def runs_on_sfpu(self) -> bool:
        """Always, as a fill has no plain-copy case."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """What Dest holds for the pack, once the fill has run on a Dest
        holding `dest_format`.

        The float fill keeps the format. The integer fill leaves its own, and
        Int32 is only modelled into a 32-bit Dest and the rest into a 16-bit one.
        """
        if self.int_format is None:
            return dest_format
        wide = dest_format in DEST_32_BIT_FORMATS
        if wide != (self.int_format == DataFormat.Int32):
            raise ValueError(
                f"an {self.int_format} fill of a {dest_format} Dest is not modelled"
            )
        return self.int_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The fill of one Dest tile holding `dest_format`, as the new Dest."""
        after = self.dest_format_after(dest_format)
        if self.int_format is None and dest_format not in _FLOAT_FORMATS:
            raise ValueError(
                f"a float fill of a {dest_format} Dest stores a float into an "
                f"integer format, which is not modelled"
            )
        if model == SfpuModel.Simplified:
            return self._simplified(dest_values, after)
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, "fill")
        if self.int_format is None:
            value = torch.tensor(float(self.value), dtype=torch.float32).item()
        elif self.int_format == DataFormat.Int32:
            value = self.value
        else:
            # The kernel loads the low 16 bits alone, into an LReg that starts at 0.
            value = self.value & 0xFFFF
        vu.sfploadi(_L1, value)
        mode = Mod0.SRCB if self.int_format is None else _FILL_INT_MODE[self.int_format]
        vu.sfpstore(_L1, mode, addr)
        return dst.read_values(after, dest_values.numel())

    def _simplified(self, dest_values: torch.Tensor, after: DataFormat) -> torch.Tensor:
        """The value in every datum, as a Dest holding `after` keeps it.

        A negative integer below Int32 is refused, as the kernel loads its low
        16 bits alone, which no longer read as the value.
        """
        if self.int_format is None:
            values = torch.full(dest_values.shape, float(self.value))
        else:
            if self.int_format != DataFormat.Int32 and self.value < 0:
                raise ValueError(
                    f"an {self.int_format} fill of {self.value} is not modelled by "
                    f"SfpuModel.Simplified. Use SfpuModel.Granular."
                )
            values = torch.full(dest_values.shape, self.value, dtype=torch.int64)
        return _simplified_store(values, after)


def _simplified_store(values: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
    """The values as a Dest holding `dest_format` keeps them.

    A Float16_b keeps the top 16 bits of an fp32, which truncates, and a
    Float16 narrows toward zero too. An integer that does not fit is refused,
    as the kernels never store one.
    """
    if dest_format == DataFormat.Float32:
        return values.to(torch.float32)
    if dest_format == DataFormat.Float16:
        return to_fp16_toward_zero(values)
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


@dataclass(frozen=True)
class Square:
    """``calculate_square``, x * x in place on one Dest tile, or
    ``op::Square`` from one SrcS slot to another.

    On Dest it loads and stores in mode SRCB, in the format Dest holds. Either
    way it is modelled for Float32 and Float16_b.
    """

    inputs: ClassVar[int] = 1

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
        """The square of one Dest tile holding `dest_format`, as the new Dest."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(
                f"a square loads in mode SRCB, which a {dest_format} Dest gives "
                f"no modelled format"
            )
        if model == SfpuModel.Simplified:
            return self._simplified(dest_values, dest_format)
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, "square")
        _config_reset(vu)
        vu.sfpload(_L0, Mod0.SRCB, addr)
        vu.sfpmul(_L0, _L0, _ZERO, _L0, MadMod1(0))
        vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())

    def apply_srcs(
        self,
        blocks: "DataTransferBlocks",
        inputs: Sequence[torch.Tensor],
        srcs_format: DataFormat,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The square of the tile in SrcS slot 0, as the output slot holds it.
        The loads and stores name the format SrcS holds."""
        (values,) = inputs
        if srcs_format not in _FLOAT_FORMATS:
            raise ValueError(f"a square of a {srcs_format} SrcS is not modelled")
        if model == SfpuModel.Simplified:
            return self._simplified(values, srcs_format)
        srcs, vu, addr = _start_srcs(blocks, inputs, srcs_format)
        mode = _MEMORY_MODE[srcs_format]
        vu.sfpload(_L0, mode, addr(SrcS(0)), SfpuReg.SRCS)
        vu.sfpmul(_L0, _L0, _ZERO, _L0, MadMod1(0))
        vu.sfpstore(_L0, mode, addr(_SRCS_OUT), SfpuReg.SRCS)
        return _read_srcs_out(srcs)

    @staticmethod
    def _simplified(dest_values: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
        """x * x, rounded once to fp32. A denormal input is zero, and so is a
        result below the normal range, which for a square is any input below
        2**-63."""
        x = dest_values.to(torch.float64)
        x = torch.where(x.abs() < 2.0**-126, 0.0, x)
        product = (x * x).to(torch.float32)
        product = torch.where(product < 2.0**-126, 0.0, product)
        return _simplified_store(product, dest_format)


#: The float modes of ``calculate_binop_with_scalar``, and the Int32 ops.
_FLOAT_SCALAR_BINOPS = frozenset(
    {
        MathOperation.ScalarAdd,
        MathOperation.ScalarSub,
        MathOperation.ScalarMul,
        MathOperation.ScalarDiv,
        MathOperation.ScalarRsub,
    }
)
_INT32_SCALAR_BINOPS = frozenset({MathOperation.AddInt32, MathOperation.SubInt32})

# SFPIADD's immediate is a signed 12-bit field.
_IMM12_MIN, _IMM12_MAX = -(2**11), 2**11 - 1


@dataclass(frozen=True)
class BinopWithScalar:
    """``calculate_binop_with_scalar``, and ``calculate_add_int32`` and
    ``calculate_sub_int32``: x op s on each Dest tile.

    `value_bits` is the 32 bits the kernel is given: an fp32 for a float op,
    where DIV gets 1 / divisor and multiplies, and an int32 for an integer
    op. The test kernel takes it as a template argument, so the compiler
    folds it into an immediate: BF16 for SFPADDI and SFPMULI, signed 12-bit
    for SFPIADD. `Granular` refuses a scalar that does not fit, as the
    kernel would then load it into an LReg.
    """

    mathop: MathOperation
    value_bits: int

    def __post_init__(self) -> None:
        if self.mathop not in _FLOAT_SCALAR_BINOPS | _INT32_SCALAR_BINOPS:
            raise ValueError(f"{self.mathop} is not a binop with a scalar")

    @property
    def runs_on_sfpu(self) -> bool:
        """Always."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    @property
    def _is_int32(self) -> bool:
        return self.mathop in _INT32_SCALAR_BINOPS

    @property
    def _scalar(self) -> float:
        """The scalar, as an fp32 or an int32."""
        bits = self.value_bits & 0xFFFFFFFF
        if self._is_int32:
            return float(bits - 2**32 if bits & 0x80000000 else bits)
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """x op s on one Dest tile holding `dest_format`, as the new Dest."""
        formats = {DataFormat.Int32} if self._is_int32 else _FLOAT_FORMATS
        if dest_format not in formats:
            raise ValueError(
                f"{self.mathop.name} on a {dest_format} Dest is not modelled"
            )
        if model == SfpuModel.Simplified:
            return self._simplified(dest_values, dest_format)
        dst, vu, addr = _start(
            blocks, dest_values, dest_format, geometry, "binop with a scalar"
        )
        if self._is_int32:
            vu.sfpload(_L0, Mod0.INT32, addr)
            vu.sfpiadd(
                self._int_immediate(), _L0, _L0, IaddMod1.ARG_IMM | IaddMod1.CC_NONE
            )
            vu.sfpstore(_L0, Mod0.INT32, addr)
            return dst.read_values(dest_format, dest_values.numel())
        imm = self._bf16_immediate()
        vu.sfpload(_L0, Mod0.SRCB, addr)
        if self.mathop == MathOperation.ScalarAdd:
            vu.sfpaddi(imm, _L0)
        elif self.mathop == MathOperation.ScalarSub:
            # The compiler adds -s.
            vu.sfpaddi(imm ^ 0x8000, _L0)
        elif self.mathop == MathOperation.ScalarRsub:
            vu.sfpmov(_L0, _L0, MovMod1.NEGATE)
            vu.sfpaddi(imm, _L0)
            if dest_format == DataFormat.Float16_b:
                vu.sfpstochrnd(
                    RoundingMode.NEAREST,
                    0,
                    _ZERO,
                    _L0,
                    _L0,
                    StochRndMod1.FP32_TO_FP16B,
                )
        else:
            vu.sfpmuli(imm, _L0)
        vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())

    def _bf16_immediate(self) -> int:
        """The fp32 scalar as the BF16 immediate the compiler folds it into."""
        bits = self.value_bits & 0xFFFFFFFF
        if bits & 0xFFFF:
            raise ValueError(
                f"a scalar of {self._scalar} is not a BF16 immediate, which is not "
                f"modelled by SfpuModel.Granular. Use SfpuModel.Simplified."
            )
        return bits >> 16

    def _int_immediate(self) -> int:
        """The signed 12-bit SFPIADD immediate: s, or -s for SUB."""
        scalar = int(self._scalar)
        imm = -scalar if self.mathop == MathOperation.SubInt32 else scalar
        if not _IMM12_MIN <= imm <= _IMM12_MAX:
            raise ValueError(
                f"an Int32 scalar of {scalar} is not a 12-bit immediate, which is "
                f"not modelled by SfpuModel.Granular. Use SfpuModel.Simplified."
            )
        return imm & 0xFFF

    def _simplified(
        self, dest_values: torch.Tensor, dest_format: DataFormat
    ) -> torch.Tensor:
        """x op s in torch. An Int32 result wraps. A float one rounds once to
        fp32, with a denormal input or result taken as zero, and RSUB rounds
        to Float16_b to nearest even before a 16-bit store."""
        x = dest_values.to(torch.float64)
        s = self._scalar
        if self._is_int32:
            total = x - s if self.mathop == MathOperation.SubInt32 else x + s
            total = torch.remainder(total + 2.0**31, 2.0**32) - 2.0**31
            return _simplified_store(total, dest_format)
        x = torch.where(x.abs() < 2.0**-126, x * 0.0, x)
        if self.mathop == MathOperation.ScalarAdd:
            result = x + s
        elif self.mathop == MathOperation.ScalarSub:
            result = x - s
        elif self.mathop == MathOperation.ScalarRsub:
            result = s - x
        else:
            result = x * s
        result = result.to(torch.float32)
        result = torch.where(result.abs() < 2.0**-126, result * 0.0, result)
        if (
            self.mathop == MathOperation.ScalarRsub
            and dest_format == DataFormat.Float16_b
        ):
            result = result.to(torch.bfloat16).to(torch.float32)
        return _simplified_store(result, dest_format)


@dataclass(frozen=True)
class Add:
    """``op::Add<>`` on SrcS, in0 + in1: one SFPADD of two floats, or a
    wrapping add of two Int32s.

    Int32 SrcS holds sign-magnitude values, so the kernel casts each input to
    two's complement before the add and the sum back after it. The cast back
    has no -2**31, which it saturates to -(2**31 - 1). The default rounding
    leaves a float sum to the store, which truncates it in a 16-bit SrcS.
    """

    inputs: ClassVar[int] = 2

    def apply_srcs(
        self,
        blocks: "DataTransferBlocks",
        inputs: Sequence[torch.Tensor],
        srcs_format: DataFormat,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The sum of the tiles in SrcS slots 0 and 1, as the output slot
        holds it."""
        if srcs_format not in _FLOAT_FORMATS | {DataFormat.Float16, DataFormat.Int32}:
            raise ValueError(f"an add of a {srcs_format} SrcS is not modelled")
        if model == SfpuModel.Simplified:
            return self._simplified(inputs, srcs_format)
        srcs, vu, addr = _start_srcs(blocks, inputs, srcs_format)
        mode = _MEMORY_MODE[srcs_format]
        vu.sfpload(_L0, mode, addr(SrcS(0)), SfpuReg.SRCS)
        vu.sfpload(_L1, mode, addr(SrcS(1)), SfpuReg.SRCS)
        if srcs_format == DataFormat.Int32:
            vu.sfpcast(_L0, _L0, CastMod1.SM32_TO_INT32)
            vu.sfpcast(_L1, _L1, CastMod1.SM32_TO_INT32)
            vu.sfpiadd(0, _L0, _L1, IaddMod1.CC_NONE)
            vu.sfpcast(_L1, _L0, CastMod1.INT32_TO_SM32)
        else:
            vu.sfpadd(_ONE, _L0, _L1, _L0, MadMod1(0))
        vu.sfpstore(_L0, mode, addr(_SRCS_OUT), SfpuReg.SRCS)
        return _read_srcs_out(srcs)

    @staticmethod
    def _simplified(
        inputs: Sequence[torch.Tensor], srcs_format: DataFormat
    ) -> torch.Tensor:
        """a + b. A float sum is rounded once to fp32, with a denormal input
        or result taken as zero. An Int32 sum wraps, and -2**31 saturates."""
        a, b = (values.to(torch.float64) for values in inputs)
        if srcs_format == DataFormat.Int32:
            total = torch.remainder(a + b + 2.0**31, 2.0**32) - 2.0**31
            return _simplified_store(total.clamp(min=-(2**31 - 1)), srcs_format)
        a, b = (torch.where(x.abs() < 2.0**-126, 0.0, x) for x in (a, b))
        total = (a + b).to(torch.float32)
        total = torch.where(total.abs() < 2.0**-126, 0.0, total)
        return _simplified_store(total, srcs_format)


#: The faces each vector mode has ``_llk_math_eltwise_sfpu_replay_faces_`` walk.
_VECTOR_MODE_FACES = {
    VectorMode.None_: (0,),
    VectorMode.R: (0, 1),
    VectorMode.C: (0, 2),
    VectorMode.RC: (0, 1, 2, 3),
}

# Dest rows between tiles, by get_dest_tile_size_log2 of a 32x32 tile.
_DEST_TILE_ROWS = 64
_FACE_DATUMS = MAX_FACE_R_DIM * MAX_FACE_R_DIM


def _check_32x32(geometry: Geometry, name: str) -> None:
    """Refuse a tile other than 32x32, as the kernels' Dest tile stride is fixed."""
    if geometry.face_r_dim != MAX_FACE_R_DIM or geometry.num_faces != 4:
        raise ValueError(
            f"{name} is modelled on 32x32 tiles, got {geometry.num_faces} faces "
            f"of {geometry.face_r_dim} rows"
        )


def _check_dest_tile(geometry: Geometry, faces: Sequence[int], name: str) -> None:
    """Refuse a tile other than 32x32, unless it fits in face 0 and the op
    walks face 0 alone, as VectorMode.None_ does."""
    if geometry.face_r_dim == MAX_FACE_R_DIM and geometry.num_faces == 4:
        return
    datums = datums_per_tile(geometry.num_faces, geometry.face_r_dim)
    if tuple(faces) != _VECTOR_MODE_FACES[VectorMode.None_] or datums > _FACE_DATUMS:
        raise ValueError(
            f"{name} is modelled on 32x32 tiles, or on a tile of at most "
            f"{_FACE_DATUMS} datums in VectorMode.None_, got {geometry.num_faces} "
            f"faces of {geometry.face_r_dim} rows walking faces {tuple(faces)}"
        )


def _start_dest_tiles(
    blocks: "DataTransferBlocks",
    operands: Sequence[torch.Tensor],
    dest_format: DataFormat,
    geometry: Geometry,
    name: str,
    faces: Sequence[int] = _VECTOR_MODE_FACES[VectorMode.RC],
) -> Tuple[Dst, VectorUnit, Callable[[int], torch.Tensor]]:
    """A Dst holding operand k in Dest tile k, a booted Vector Unit with one
    pass per two rows of `faces`, and the Dest address of each pass in a tile.
    A tile smaller than 32x32 sits at the start of its 32x32 Dest tile.
    """
    _check_dest_tile(geometry, faces, name)
    dst = blocks.sfpu_dst()
    for tile, values in enumerate(operands):
        dst.write_values(values, dest_format, row=tile * _DEST_TILE_ROWS)
    step = torch.arange(_PASSES_PER_FACE) * _SFP_ROWS
    rows = torch.cat([face * MAX_FACE_R_DIM + step for face in faces])
    vu = blocks.sfpu_vector_unit(dst, rows.numel())
    harness_boot(vu)

    def addr(tile: int) -> torch.Tensor:
        return tile * _DEST_TILE_ROWS + rows

    return dst, vu, addr


def _read_dest_tile(
    dst: Dst,
    dest_format: DataFormat,
    tile: int,
    datums: int = _DEST_TILE_ROWS * Dst.COLUMNS,
) -> torch.Tensor:
    """The first `datums` of Dest tile `tile`, as the packer reads them."""
    return dst.read_values(dest_format, datums, row=tile * _DEST_TILE_ROWS)


@dataclass(frozen=True)
class Where:
    """``calculate_where``: out = in1 where in0 is not zero, else in2, over
    the faces `vector_mode` selects.

    The operands sit in Dest tiles 0, 1 and 2, and the result goes to
    `out_tile`. Faces outside `vector_mode` keep what that tile held, an
    operand or, past them, the zeros of a cleared Dest. The condition is
    tested as a 32-bit integer, so a -0.0 takes in1.
    """

    vector_mode: VectorMode = VectorMode.RC
    out_tile: int = 0

    inputs: ClassVar[int] = 3

    def __post_init__(self) -> None:
        if self.vector_mode not in _VECTOR_MODE_FACES:
            raise ValueError(f"where in {self.vector_mode} is not modelled")
        if self.out_tile < 0:
            raise ValueError(f"out_tile must not be negative, got {self.out_tile}")

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """Every operand lands in the Dest format."""
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The out tile, once where has run on Dest tiles holding `operands`
        in `dest_format`."""
        if dest_format not in _FLOAT_FORMATS | {DataFormat.Int32}:
            raise ValueError(f"where on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            _check_32x32(geometry, "where")
            return self._simplified(operands, dest_format)
        dst, vu, addr = _start_dest_tiles(
            blocks,
            operands,
            dest_format,
            geometry,
            "where",
            _VECTOR_MODE_FACES[self.vector_mode],
        )
        mode = Mod0.INT32 if dest_format == DataFormat.Int32 else Mod0.SRCB
        # The false operand loads first, as SFPLOAD follows the lane flags.
        vu.sfpload(_L1, mode, addr(2))
        vu.sfpload(_L0, mode, addr(0))
        vu.sfpsetcc(0, _L0, SetccMod1.LREG_NE0)
        vu.sfpload(_L1, mode, addr(1))
        vu.sfpencc(0, EnccMod1(0))
        vu.sfpstore(_L1, mode, addr(self.out_tile))
        return _read_dest_tile(dst, dest_format, self.out_tile)

    def _simplified(
        self, operands: Sequence[torch.Tensor], dest_format: DataFormat
    ) -> torch.Tensor:
        """The select in torch, with a float below the normal range stored as
        a zero of its sign."""
        cond, true_val, false_val = (x.to(torch.float64) for x in operands)
        taken = (cond != 0) | torch.signbit(cond)
        selected = torch.where(taken, true_val, false_val)
        if dest_format != DataFormat.Int32:
            selected = torch.where(selected.abs() < 2.0**-126, selected * 0.0, selected)
        if self.out_tile < len(operands):
            out = operands[self.out_tile].to(torch.float64)
        else:
            out = torch.zeros_like(cond)
        face = torch.arange(cond.numel()) // (MAX_FACE_R_DIM * MAX_FACE_R_DIM)
        processed = torch.isin(face, torch.tensor(_VECTOR_MODE_FACES[self.vector_mode]))
        result = torch.where(processed, selected, out)
        if dest_format == DataFormat.Int32:
            # Every datum is one Dest already held, -2**31 included.
            return result.to(torch.int32)
        return _simplified_store(result, dest_format)


def _flush(values: torch.Tensor) -> torch.Tensor:
    """A float below the fp32 normal range as a zero of its sign."""
    return torch.where(values.abs() < 2.0**-126, values * 0.0, values)


def _to_fp32(values: torch.Tensor) -> torch.Tensor:
    """Rounded once to fp32, then flushed, as the MAD sub-unit leaves it."""
    return _flush(values.to(torch.float32).to(torch.float64))


def _round_to_dest(vu: VectorUnit, vd: int, dest_format: DataFormat) -> None:
    """The SFPSTOCHRND to FP16B, to nearest even, that the ternary kernels run
    before a store into a 16-bit Dest, which would otherwise truncate."""
    if dest_format == DataFormat.Float16_b:
        vu.sfpstochrnd(
            RoundingMode.NEAREST, 0, _ZERO, vd, vd, StochRndMod1.FP32_TO_FP16B
        )


def _simplified_ternary_store(
    result: torch.Tensor, dest_format: DataFormat
) -> torch.Tensor:
    """An fp32 result rounded to Float16_b to nearest even for a 16-bit Dest,
    as `_round_to_dest`, and stored."""
    if dest_format == DataFormat.Float16_b:
        result = result.to(torch.float32).to(torch.bfloat16).to(torch.float32)
    return _simplified_store(result, dest_format)


@dataclass(frozen=True)
class Lerp:
    """``calculate_lerp``: in0 + in2 * (in1 - in0), from Dest tiles 0, 1 and
    2 over tile 0.

    The difference is one SFPADD and the rest one SFPMAD, each rounded once to
    fp32. Into a 16-bit Dest the result rounds to Float16_b to nearest even
    before the store.
    """

    inputs: ClassVar[int] = 3
    out_tile: ClassVar[int] = 0

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """Every operand lands in the Dest format."""
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """Tile 0, once lerp has run on Dest tiles holding `operands` in
        `dest_format`."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"lerp on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            _check_32x32(geometry, "lerp")
            start, end, weight = (_flush(x.to(torch.float64)) for x in operands)
            diff = _to_fp32(end - start)
            return _simplified_ternary_store(
                _to_fp32(weight * diff + start), dest_format
            )
        dst, vu, addr = _start_dest_tiles(
            blocks, operands, dest_format, geometry, "lerp"
        )
        _config_reset(vu)
        vu.sfpload(_L0, Mod0.SRCB, addr(0))
        vu.sfpload(_L1, Mod0.SRCB, addr(1))
        vu.sfpload(_L2, Mod0.SRCB, addr(2))
        # -1.0 * in0 + in1.
        vu.sfpadd(_ONE, _L0, _L1, _L1, MadMod1.NEGATE_VA)
        vu.sfpmad(_L2, _L1, _L0, _L2, MadMod1(0))
        _round_to_dest(vu, _L2, dest_format)
        vu.sfpstore(_L2, Mod0.SRCB, addr(0))
        return _read_dest_tile(dst, dest_format, 0)


@dataclass(frozen=True)
class Mac:
    """``calculate_mac``: in0 * in1 + in2, from Dest tiles 0, 1 and 2 over
    tile 0, as one SFPMAD rounded once to fp32.

    It loads and stores in mode FP32 from a 32-bit Dest and SRCB from a
    16-bit one, into which the result rounds to Float16_b to nearest even
    before the store.
    """

    inputs: ClassVar[int] = 3
    out_tile: ClassVar[int] = 0

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """Every operand lands in the Dest format."""
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """Tile 0, once mac has run on Dest tiles holding `operands` in
        `dest_format`."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"mac on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            _check_32x32(geometry, "mac")
            a, b, c = (_flush(x.to(torch.float64)) for x in operands)
            return _simplified_ternary_store(_to_fp32(a * b + c), dest_format)
        dst, vu, addr = _start_dest_tiles(
            blocks, operands, dest_format, geometry, "mac"
        )
        _config_reset(vu)
        mode = Mod0.FP32 if dest_format == DataFormat.Float32 else Mod0.SRCB
        for vd, tile in ((_L0, 0), (_L1, 1), (_L2, 2)):
            vu.sfpload(vd, mode, addr(tile))
        vu.sfpmad(_L0, _L1, _L2, _L0, MadMod1(0))
        _round_to_dest(vu, _L0, dest_format)
        vu.sfpstore(_L0, mode, addr(0))
        return _read_dest_tile(dst, dest_format, 0)


# The constants `_init_swiglu_` loads: the clamp limit, twice it, and alpha as
# the fp32 0x3FD9DB23.
_SWIGLU_LIMIT = 7.0
_SWIGLU_ALPHA = struct.unpack("<f", struct.pack("<I", 0x3FD9DB23))[0]
_L4, _L5, _L6, _L7 = 4, 5, 6, 7


@dataclass(frozen=True)
class Swiglu:
    """``_calculate_swiglu_``: (clip(up, -7, 7) + 1) * g * sigmoid(1.702 * g)
    with g = min(gate, 7), from gate in Dest tile 0 and up in tile 1 into
    tile 2.

    The clamps are ReLUs between SFPMADs, each rounded to fp32, so a small
    gate comes back as 7 - (7 - gate), not exactly. The sigmoid is the
    reciprocal of 1 + exp(-alpha * g), with the SFPNONLINEAR estimators taken
    as exact. The result is stored with no rounding first, so a 16-bit Dest
    truncates it.
    """

    inputs: ClassVar[int] = 2
    out_tile: ClassVar[int] = 2

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """Every operand lands in the Dest format."""
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """Tile 2, once swiglu has run on Dest tiles holding `operands` in
        `dest_format`."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"swiglu on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            _check_32x32(geometry, "swiglu")
            return _simplified_store(self._simplified(*operands), dest_format)
        dst, vu, addr = _start_dest_tiles(
            blocks, operands, dest_format, geometry, "swiglu"
        )
        vu.sfploadi(_L4, _SWIGLU_LIMIT)
        vu.sfploadi(_L5, 2 * _SWIGLU_LIMIT)
        vu.sfploadi(_L6, _SWIGLU_ALPHA)
        vu.sfpload(_L0, Mod0.SRCB, addr(0))
        vu.sfpload(_L1, Mod0.SRCB, addr(1))
        relu, exp, recip = (
            NonlinearMod1.RELU,
            NonlinearMod1.EXP,
            NonlinearMod1.RECIP,
        )
        # The kernel's order, which interleaves the gate and up chains.
        vu.sfpmad(_ONE, _L0, _L4, _L3, MadMod1.NEGATE_VA)
        vu.sfpmad(_ONE, _L1, _L4, _L2, MadMod1(0))
        vu.sfpnonlinear(_L3, _L3, relu)
        vu.sfpnonlinear(_L2, _L2, relu)
        vu.sfpmad(_ONE, _L3, _L4, _L0, MadMod1.NEGATE_VA)
        vu.sfpmad(_ONE, _L2, _L5, _L2, MadMod1.NEGATE_VA)
        vu.sfpmul(_L6, _L0, _ZERO, _L3, MadMod1(0))
        vu.sfpnonlinear(_L2, _L2, relu)
        vu.sfpmov(_L3, _L7, MovMod1.NEGATE)
        vu.sfpmad(_ONE, _L2, _L4, _L1, MadMod1.NEGATE_VA)
        vu.sfpnonlinear(_L7, _L3, exp)
        vu.sfpadd(_ONE, _L1, _ONE, _L2, MadMod1(0))
        vu.sfpadd(_ONE, _L3, _ONE, _L7, MadMod1(0))
        vu.sfpnonlinear(_L7, _L3, recip)
        vu.sfpmul(_L0, _L3, _ZERO, _L7, MadMod1(0))
        vu.sfpmul(_L2, _L7, _ZERO, _L0, MadMod1(0))
        vu.sfpstore(_L0, Mod0.SRCB, addr(self.out_tile))
        return _read_dest_tile(dst, dest_format, self.out_tile)

    @staticmethod
    def _simplified(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """The kernel's chain on the whole tile, each step rounded to fp32."""
        gate, up = (_flush(x.to(torch.float64)) for x in (gate, up))
        limit = _SWIGLU_LIMIT
        gate = _to_fp32(limit - nonlinear_relu(_to_fp32(limit - gate)))
        up = nonlinear_relu(_to_fp32(2 * limit - nonlinear_relu(_to_fp32(up + limit))))
        up = _to_fp32(limit - up)
        exp = nonlinear_exp(-_to_fp32(_SWIGLU_ALPHA * gate))
        sigmoid = nonlinear_recip(_to_fp32(exp + 1.0))
        return _to_fp32(_to_fp32(up + 1.0) * _to_fp32(gate * sigmoid))


class _FloatTernary:
    """A ternary kernel written in SFPI over Dest tiles 0, 1 and 2, result
    over tile 0, modelled on its values: each SFPU step rounded once to fp32
    and, into a 16-bit Dest, the result rounded to Float16_b to nearest even
    before the store."""

    inputs: ClassVar[int] = 3
    out_tile: ClassVar[int] = 0

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """Every operand lands in the Dest format."""
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The result stays in the Dest format."""
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """Tile 0, once the kernel has run on Dest tiles holding `operands` in
        `dest_format`. Both models compute the same values."""
        name = type(self).__name__.lower()
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"{name} on a {dest_format} Dest is not modelled")
        _check_32x32(geometry, name)
        a, b, c = (_flush(x.to(torch.float64)) for x in operands)
        return _simplified_ternary_store(self._values(a, b, c), dest_format)

    def _values(
        self, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
    ) -> torch.Tensor:
        raise NotImplementedError


def _reciprocal(values: torch.Tensor) -> torch.Tensor:
    """The Newton-refined SFPU reciprocal, as the correctly rounded fp32 one.
    The kernel's lands within a few fp32 ULP of it."""
    return _to_fp32(1.0 / values)


@dataclass(frozen=True)
class Addcmul(_FloatTernary):
    """``calculate_addcmul``: in0 + value * in1 * in2, as one multiply by the
    scalar `value` and one SFPMAD."""

    value: float

    def _values(self, a, b, c):
        return _to_fp32(_to_fp32(self.value * b) * c + a)


@dataclass(frozen=True)
class Addcdiv(_FloatTernary):
    """``calculate_addcdiv``: in0 + value * in1 / in2, as one multiply by the
    scalar `value`, the reciprocal of in2, and one SFPMAD."""

    value: float

    def _values(self, a, b, c):
        return _to_fp32(_to_fp32(b * self.value) * _reciprocal(c) + a)


@dataclass(frozen=True)
class SnakeBeta(_FloatTernary):
    """``calculate_snake_beta``: x + sin(alpha * x)^2 / beta, with x, alpha
    and beta in Dest tiles 0, 1 and 2.

    The sine is torch's, rounded to fp32, where the kernel runs a range
    reduction and a minimax polynomial, and the division is the reciprocal of
    beta and one SFPMAD.
    """

    def _values(self, a, b, c):
        sine = _to_fp32(torch.sin(_to_fp32(b * a)))
        return _to_fp32(_to_fp32(sine * sine) * _reciprocal(c) + a)


@runtime_checkable
class MultiDestOp(Protocol):
    """An op that reads Dest tiles 0 to `inputs` - 1, each holding one
    operand's tile, and leaves its result in Dest tile `out_tile`."""

    inputs: int
    out_tile: int

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """The format operand `operand` lands in, in a Dest of `dest_format`."""

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest holds once the op has run on `dest_format`."""

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The out tile, in the format `dest_format_after` gives."""


@runtime_checkable
class DestBlockOp(Protocol):
    """An op on a block of Dest tiles at once, each holding one tile of the
    operand, which it leaves in place."""

    def block_tiles(self, tiles: int, dest_format: DataFormat) -> int:
        """How many of the run's `tiles` sit in Dest together."""

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest holds once the op has run on `dest_format`."""

    def apply_block(
        self,
        blocks: "DataTransferBlocks",
        tiles: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> List[torch.Tensor]:
        """The block's tiles, in the format `dest_format_after` gives."""


@runtime_checkable
class TileOp(Protocol):
    """An op on one Dest tile at a time, in place."""

    @property
    def runs_on_sfpu(self) -> bool:
        """Whether the op runs on the SFPU, rather than being the copy alone."""

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest holds once the op has run on `dest_format`."""

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The tile, as the new Dest."""


@runtime_checkable
class SrcsTileOp(Protocol):
    """An op from SrcS slots 0 to `inputs` - 1 into the output slot."""

    inputs: int

    def apply_srcs(
        self,
        blocks: "DataTransferBlocks",
        inputs: Sequence[torch.Tensor],
        srcs_format: DataFormat,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The output slot."""


#: An op `SfpuGolden` runs on each tile in Dest, or in SrcS.
SfpuOp = Union[TileOp, SrcsTileOp, MultiDestOp, DestBlockOp]


def sfpu_on_dest_step(
    blocks: "DataTransferBlocks", op: TileOp, cfg: OpConfig, slot: Slot
) -> Step:
    """`op`, in place on the Dest tile `slot`, which holds `cfg`'s Dest
    format."""

    def run(regs: Registers) -> None:
        regs[slot] = op.apply(
            blocks,
            regs[slot],
            cfg.dest_format,
            cfg.geometry,
            cfg.sfpu_model,
        )

    return Step(
        f"{type(op).__name__.lower()}({slot})",
        run,
        reads=(slot,),
        writes=(slot,),
    )


#: The ops `SfpuGolden` runs on SrcS and the ones it runs on Dest. An op
#: that is its own module (``pipelines/sfpu_<name>.py``) is one of these by
#: its shape, so this module never imports it.
_SRCS_OPS = (SrcsTileOp,)
_DEST_OPS = (TileOp, MultiDestOp, DestBlockOp)


class SfpuGolden(Golden):
    """An SFPU op on each tile, between the copy into Dest and the pack, or
    between the unpack to SrcS and the pack from it, as the SFPU test kernels
    run it."""

    op_name = "sfpu"

    def __init__(
        self,
        op: SfpuOp,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        unpack_to_dest: bool = True,
        unpack_to_srcs: bool = False,
    ):
        """`op` runs on every tile. `unpack_to_dest` and `unpack_to_srcs` are
        the harness's flags. `unpack_to_srcs` unpacks each operand's tile to
        SrcS, where the op runs and the packer reads it. Otherwise the op
        runs on Dest, which `unpack_to_dest` unpacks each tile straight to,
        and which False reaches through SrcA and a MOV, as the kernel's A2D
        datacopy does."""
        super().__init__(arch, blocks)
        if unpack_to_srcs:
            modelled = isinstance(op, _SRCS_OPS)
        else:
            modelled = isinstance(op, _DEST_OPS)
        if not modelled:
            where = "SrcS" if unpack_to_srcs else "Dest"
            raise ValueError(f"{type(op).__name__} on {where} is not modelled")
        self.op = op
        self.unpack_to_dest = unpack_to_dest
        self.unpack_to_srcs = unpack_to_srcs

    def operand_geometry(self, geometry: Geometry) -> Geometry:
        """Slices for SrcS. Only an MX buffer lays them out differently from
        tiles, and it lands in SrcS as Float16_b, so in 16-bit slices."""
        if not self.unpack_to_srcs:
            return geometry
        return geometry.but(use_srcs=True, dest_acc=False)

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
        if self.unpack_to_srcs:
            return self._srcs_chain(cfg)
        if isinstance(self.op, MultiDestOp):
            return self._multi_dest_chain(cfg)
        if isinstance(self.op, DestBlockOp):
            return self._dest_block_chain(cfg)
        # The packer reads what the op leaves in Dest.
        pack_cfg = replace(cfg, dest_format=self.op.dest_format_after(cfg.dest_format))
        chain = Chain()
        for group in self.tile_groups(cfg):
            dests = [Dest(tile) for tile in group]
            self._copy_to_dest(chain, cfg, [In(0, tile) for tile in group], dests)
            if self.op.runs_on_sfpu:
                for dest in dests:
                    chain.then(self.sfpu_on_dest(cfg, dest))
            chain.then(
                self.dest_to_l1(
                    pack_cfg, into=[Out(tile) for tile in group], source=dests
                )
            )
        return chain

    def _copy_to_dest(
        self,
        chain: Chain,
        cfg: OpConfig,
        source: Union[In, Sequence[In]],
        into: Union[Dest, Sequence[Dest]],
    ) -> None:
        """The tiles `source` into the Dest tiles `into`, unpacked straight
        to them, or through SrcA and the A2D datacopy."""
        operand = (source if isinstance(source, In) else source[0]).operand
        if self.unpack_to_dest:
            chain.then(self.l1_to_dest(cfg, source=source, into=into, index=operand))
            return
        chain.then(self.l1_to_srcA(cfg, source=source, index=operand))
        chain.then(
            self.src_to_dest(
                cfg,
                lambda regs: regs[Reg.SRC_A],
                into=into,
                mov=True,
                name="datacopy",
            )
        )

    def _multi_dest_chain(self, cfg: OpConfig) -> Chain:
        """Per output tile, operand k copied to Dest tile k in the format the
        op reads it in, the op, and the pack of its out tile, in the format
        the op leaves there."""
        operands = tuple(Dest(k) for k in range(self.op.inputs))
        out = Dest(self.op.out_tile)
        pack_cfg = replace(cfg, dest_format=self.op.dest_format_after(cfg.dest_format))

        def run(regs: Registers) -> None:
            regs[out] = self.op.apply(
                self.blocks,
                [regs[slot] for slot in operands],
                cfg.dest_format,
                cfg.geometry,
                cfg.sfpu_model,
            )

        name = f"{type(self.op).__name__.lower()}({out})"
        chain = Chain()
        for tile in range(cfg.output_tiles):
            for k, slot in enumerate(operands):
                operand_cfg = replace(
                    cfg, dest_format=self.op.operand_dest_format(k, cfg.dest_format)
                )
                self._copy_to_dest(chain, operand_cfg, In(k, tile), slot)
            chain.then(Step(name, run, reads=operands, writes=(out,)))
            chain.then(self.dest_to_l1(pack_cfg, into=Out(tile), source=out))
        return chain

    def _dest_block_chain(self, cfg: OpConfig) -> Chain:
        """Per block of the op's size, its tiles copied to Dest tiles 0 on,
        the op on all of them, and the pack of each."""
        size = self.op.block_tiles(cfg.output_tiles, cfg.dest_format)
        pack_cfg = replace(cfg, dest_format=self.op.dest_format_after(cfg.dest_format))
        chain = Chain()
        for start in range(0, cfg.output_tiles, size):
            tiles = range(start, min(start + size, cfg.output_tiles))
            slots = tuple(Dest(k) for k in range(len(tiles)))
            self._copy_to_dest(chain, cfg, [In(0, tile) for tile in tiles], slots)
            chain.then(self.sfpu_on_dest_block(cfg, slots))
            if self.packs_tiles_together(pack_cfg):
                chain.then(
                    self.dest_to_l1(
                        pack_cfg, into=[Out(tile) for tile in tiles], source=slots
                    )
                )
            else:
                for tile, slot in zip(tiles, slots):
                    chain.then(self.dest_to_l1(pack_cfg, into=Out(tile), source=slot))
        return chain

    def sfpu_on_dest_block(self, cfg: OpConfig, slots: Tuple[Slot, ...]) -> Step:
        """The op, in place on the Dest tiles `slots`."""

        def run(regs: Registers) -> None:
            results = self.op.apply_block(
                self.blocks,
                [regs[slot] for slot in slots],
                cfg.dest_format,
                cfg.geometry,
                cfg.sfpu_model,
            )
            for slot, values in zip(slots, results):
                regs[slot] = values

        return Step(
            f"{type(self.op).__name__.lower()}({len(slots)} tiles)",
            run,
            reads=slots,
            writes=slots,
        )

    def sfpu_on_dest(self, cfg: OpConfig, slot: Slot) -> Step:
        """The op, in place on the Dest tile `slot`."""
        return sfpu_on_dest_step(self.blocks, self.op, cfg, slot)

    def _srcs_chain(self, cfg: OpConfig) -> Chain:
        """Per tile, each operand unpacked to its SrcS slot, the op, and the
        pack of the output slot."""
        srcs_format = self.blocks.srcs_format(
            cfg.in_formats[0], cfg.dest_format in DEST_32_BIT_FORMATS
        )
        chain = Chain()
        for tile in range(cfg.output_tiles):
            for slot in range(self.op.inputs):
                chain.then(
                    self.l1_to_srcS(
                        cfg, source=In(slot, tile), into=SrcS(slot), index=slot
                    )
                )
            chain.then(self.sfpu_on_srcs(cfg, srcs_format))
            chain.then(self.srcs_to_l1(cfg, srcs_format, into=Out(tile)))
        return chain

    def sfpu_on_srcs(self, cfg: OpConfig, srcs_format: DataFormat) -> Step:
        """The op, from the SrcS input slots to the output slot."""
        inputs = tuple(SrcS(slot) for slot in range(self.op.inputs))

        def run(regs: Registers) -> None:
            regs[_SRCS_OUT] = self.op.apply_srcs(
                self.blocks,
                [regs[slot] for slot in inputs],
                srcs_format,
                cfg.sfpu_model,
            )

        return Step(
            f"{type(self.op).__name__.lower()}({_SRCS_OUT})",
            run,
            reads=inputs,
            writes=(_SRCS_OUT,),
        )


__all__ = [
    "Add",
    "BinopWithScalar",
    "DestBlockOp",
    "Fill",
    "Lerp",
    "Mac",
    "MultiDestOp",
    "SfpuGolden",
    "SfpuOp",
    "SrcsTileOp",
    "Square",
    "TileOp",
    "Typecast",
    "Where",
    "harness_boot",
]

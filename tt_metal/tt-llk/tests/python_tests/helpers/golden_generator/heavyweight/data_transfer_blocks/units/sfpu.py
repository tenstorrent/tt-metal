# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The Quasar Vector Unit (SFPU), one instruction at a time.

Like `units/fpu.py`, it works on values: Dst and the LRegs hold numbers, every
instruction is torch arithmetic, and the hardware's precision rules apply
where a value is rounded or stored. See `README.md`, "units/sfpu.py".

Values are float64, which holds every fp32 and every 32-bit integer exactly,
so one tensor serves the float and the integer instructions alike.
"""

import struct
from enum import IntEnum, IntFlag
from typing import Callable, Optional, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict

from ..storage import truncate_mantissa

LANES = 32
_LANE = torch.arange(LANES)
_INT32_MAX = 2**31 - 1
_MIN_NORMAL = 2.0**-126
_BF16_MANTISSA_BITS = 7


class Mod0(IntEnum):
    """The Dst data format of an SFPLOAD or SFPSTORE, MOD0_FMT_* in the ISA."""

    SRCB = 0
    FP16 = 1
    BF16 = 2
    FP32 = 3
    INT32 = 4
    INT8 = 5
    UINT16 = 6
    HI16 = 7
    INT16 = 8
    LO16 = 9
    INT32_ALL = 10
    UINT8 = 11
    INT32_SM = 12
    INT8_COMP = 13
    LO16_ONLY = 14
    HI16_ONLY = 15


class SfpuReg(IntEnum):
    """The register an SFPLOAD or SFPSTORE reaches, bit 10 of its address."""

    DST = 0
    SRCS = 1


class CastMod1(IntEnum):
    """The conversion an SFPCAST does."""

    SM32_TO_FP32_RNE = 0
    SM32_TO_FP32_STOCH = 1
    SM32_TO_INT32 = 2
    INT32_TO_SM32 = 3
    FP32_TO_SM32_RNE = 4
    FP32_TO_SM32_STOCH = 5


class StochRndMod1(IntEnum):
    """The narrowing an SFPSTOCHRND does, across its three flavours."""

    FP32_TO_FP16A = 0
    FP32_TO_FP16B = 1
    FP32_TO_UINT8 = 2
    FP32_TO_INT8 = 3
    INT32_TO_UINT8 = 4
    INT32_TO_INT8 = 5
    FP32_TO_UINT16 = 6
    FP32_TO_INT16 = 7


class RoundingMode(IntEnum):
    """SFPSTOCHRND's rounding. Stochastic needs the PRNG, which is not modelled."""

    NEAREST = 0
    STOCH = 1
    ZERO = 2


class NonlinearMod1(IntEnum):
    """The function an SFPNONLINEAR approximates."""

    RECIP = 0
    NEG_RECIP = 1
    RELU = 2
    SQRT = 3
    EXP = 4
    TANH = 5


class AbsMod1(IntEnum):
    """Whether SFPABS reads its lanes as an integer or as fp32."""

    INT = 0
    FLOAT = 1


class GtMod1(IntFlag):
    """What an SFPGT writes with its comparison."""

    SET_CC = 1
    MUTATE_STACK = 2
    MUTATE_OR = 4
    SET_VD = 8


class SetccMod1(IntEnum):
    """The comparison an SFPSETCC writes to the lane flags."""

    LREG_LT0 = 0
    IMM_BIT0 = 1
    LREG_NE0 = 2
    LREG_GTE0 = 4
    LREG_EQ0 = 6
    CLEAR = 8


class MovMod1(IntFlag):
    """SFPMOV's modifiers."""

    NEGATE = 1
    ALL_LANES_ENABLED = 2
    FROM_SPECIAL = 8


class MadMod1(IntFlag):
    """SFPMAD's and SFPMUL's modifiers."""

    NEGATE_VA = 1
    NEGATE_VC = 2
    INDIRECT_VA = 4
    INDIRECT_VD = 8


class IaddMod1(IntFlag):
    """SFPIADD's modifiers. With none set it adds LReg[VC] and LReg[VD] and
    sets the lane flags where the sum is negative."""

    ARG_IMM = 1
    ARG_2SCOMP_LREG_DST = 2
    CC_NONE = 4
    CC_GTE0 = 8


class ShftMod1(IntFlag):
    """SFPSHFT's Mod1: the amount is `imm12` rather than LReg[VC], and a
    right shift is arithmetic."""

    ARG_IMM = 1
    ARITHMETIC = 2
    ARG_IMM_USE_VC = 4


class EnccMod1(IntFlag):
    """SFPENCC's modifiers."""

    EC = 1
    EI = 2
    RI = 8


class ConfigMod1(IntFlag):
    """SFPCONFIG's modifiers. A bitwise XOR is BITWISE_OR | BITWISE_AND."""

    IMM16_IS_VALUE = 1
    BITWISE_OR = 2
    BITWISE_AND = 4
    IMM16_IS_LANE_MASK = 8


class SwapMod1(IntEnum):
    """SFPSWAP's modes. Only the two that act the same in every lane are
    modelled."""

    SWAP = 0
    VEC_MIN_MAX = 1


class LaneConfig(IntFlag):
    """The LaneConfig fields modelled, written by SFPCONFIG of VD=15."""

    ENABLE_DEST_INDEX = 4


class Shft2Mod1(IntEnum):
    """SFPSHFT2's modes. Only the rotate within each row of 8 lanes is
    modelled."""

    SUBVEC_SHFLROR1 = 3


#: The Dest format each load and store mode reads or writes. SRCB takes the
#: format Dest holds.
_MODE_FORMAT = {
    Mod0.FP32: DataFormat.Float32,
    Mod0.FP16: DataFormat.Float16,
    Mod0.BF16: DataFormat.Float16_b,
    Mod0.INT32: DataFormat.Int32,
    Mod0.INT16: DataFormat.Int16,
    Mod0.UINT16: DataFormat.UInt16,
    Mod0.INT8: DataFormat.Int8,
    Mod0.UINT8: DataFormat.UInt8,
}
_32_BIT_FORMATS = frozenset({DataFormat.Float32, DataFormat.Int32})
#: The modes that move a float Dest's datums as opaque bits: INT32 on a
#: 32-bit Dest keeps all 32 with no flush, and UINT16 on a 16-bit one loads
#: the 16 bits zero extended and stores the low 16.
_OPAQUE_MODES = {
    (Mod0.INT32, DataFormat.Float32),
    (Mod0.UINT16, DataFormat.Float16_b),
}


def _fp32(bits: int) -> float:
    """The fp32 value of a 32-bit pattern."""
    return struct.unpack("<f", struct.pack("<I", bits))[0]


#: LReg[11] to LReg[14] after reset, which are also the SFPCONFIG defaults.
_CONFIG_DEFAULTS = {
    11: -1.0,
    12: 2.0**-9,
    13: _fp32(0xBF2CC4C7),
    14: _fp32(0xBEB08FF9),
}


def flush_to_zero(values: torch.Tensor) -> torch.Tensor:
    """A value below the fp32 normal range becomes a zero of its sign."""
    return torch.where(values.abs() < _MIN_NORMAL, values * 0.0, values)


def to_fp16_toward_zero(values: torch.Tensor) -> torch.Tensor:
    """Float16 values narrowed toward zero, never to nearest, as SFPSTORE
    narrows an fp32."""
    nearest = values.to(torch.float32).to(torch.float16)
    grew = nearest.to(torch.float64).abs() > values.to(torch.float64).abs()
    return torch.where(
        grew, torch.nextafter(nearest, torch.zeros_like(nearest)), nearest
    )


def _bf16_immediate(imm16: int) -> float:
    """The fp32 value of a BF16 immediate, its top 16 bits."""
    return _fp32((imm16 & 0xFFFF) << 16)


def _mad(
    a: Union[torch.Tensor, float],
    b: Union[torch.Tensor, float],
    c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """a * b + c as the MAD sub-unit computes it, rounded once to fp32. A
    denormal input is zero, a product beyond the fp32 range is infinite
    before the add, and a result below the normal range is a zero of its
    sign. Without `c` the result is the product, whose zero keeps its sign."""
    a, b = (flush_to_zero(torch.as_tensor(x, dtype=torch.float64)) for x in (a, b))
    product = a * b
    product = torch.where(product.abs() >= 2.0**128, product * float("inf"), product)
    total = product if c is None else product + flush_to_zero(c)
    return flush_to_zero(_to_fp32(total))


def nonlinear_relu(x: torch.Tensor) -> torch.Tensor:
    """SFPNONLINEAR's ReLU: zero for a negative input, -0.0 included. A NaN
    passes."""
    return torch.where(torch.signbit(x) & ~x.isnan(), 0.0, x)


def nonlinear_recip(x: torch.Tensor) -> torch.Tensor:
    """SFPNONLINEAR's reciprocal, as 1/x rounded to fp32.

    The hardware reads it from a table with 7 mantissa bits, which is not
    modelled. A zero or denormal gives the infinity of its sign, and an
    infinity or a magnitude of 2**126 or more a zero of its sign. A NaN passes.
    """
    sign = torch.where(torch.signbit(x), -1.0, 1.0).to(torch.float64)
    magnitude = x.abs()
    value = _to_fp32(1.0 / x)
    value = torch.where(magnitude >= 2.0**126, sign * 0.0, value)
    return torch.where(magnitude < _MIN_NORMAL, sign * float("inf"), value)


def nonlinear_exp(x: torch.Tensor) -> torch.Tensor:
    """SFPNONLINEAR's exponential, as e**x rounded to fp32.

    The hardware reads it from a table with 12 mantissa bits, which is not
    modelled. Below 2**-10 in magnitude the result is 1.0. From 128 up it is
    infinite, from -128 down zero, and a result below the normal range is zero.
    A NaN passes.
    """
    value = flush_to_zero(_to_fp32(torch.exp(x)))
    value = torch.where(x.abs() >= 128.0, torch.where(x > 0, float("inf"), 0.0), value)
    return torch.where(x.abs() < 2.0**-10, 1.0, value).to(torch.float64)


def _wrap_int32(values: torch.Tensor) -> torch.Tensor:
    """An integer as a 32-bit two's complement register keeps it."""
    return torch.remainder(values + 2.0**31, 2.0**32) - 2.0**31


def _word(values: torch.Tensor) -> torch.Tensor:
    """The 32-bit two's complement word of an integer, as an int64."""
    return values.to(torch.int64) & 0xFFFFFFFF


def _from_word(word: torch.Tensor) -> torch.Tensor:
    """The integer a 32-bit word holds, read as two's complement."""
    return _wrap_int32(word.to(torch.float64))


def _to_fp32(values: torch.Tensor) -> torch.Tensor:
    """Round to the nearest fp32, ties to even, kept as float64."""
    return values.to(torch.float32).to(torch.float64)


def _to_bf16(values: torch.Tensor, nearest: bool) -> torch.Tensor:
    """Narrow to Float16_b precision, to nearest even or toward zero."""
    if nearest:
        return values.to(torch.float32).to(torch.bfloat16).to(torch.float64)
    return truncate_mantissa(values, _BF16_MANTISSA_BITS).to(torch.float64)


def _bf16_bits(values: torch.Tensor) -> torch.Tensor:
    """The 16 bits of Float16_b values, as integers."""
    word = values.to(torch.float32).view(torch.int32).to(torch.int64)
    return ((word >> 16) & 0xFFFF).to(torch.float64)


def _from_bf16_bits(bits: torch.Tensor) -> torch.Tensor:
    """The Float16_b values the low 16 bits of `bits` encode."""
    word = (bits.to(torch.int64) & 0xFFFF) << 16
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.view(torch.float32).to(torch.float64)


def _to_int(
    values: torch.Tensor,
    max_magnitude: int,
    *,
    keeps_sign: bool,
    nearest: bool,
    nan_magnitude: int = 0,
) -> torch.Tensor:
    """A float as a bounded integer: the magnitude rounded and saturated, with
    the sign kept or dropped."""
    magnitude = values.abs()
    magnitude = torch.round(magnitude) if nearest else torch.floor(magnitude)
    magnitude = torch.where(values.isnan(), float(nan_magnitude), magnitude)
    magnitude = magnitude.clamp(max=max_magnitude)
    if keeps_sign:
        return torch.where(values < 0, -magnitude, magnitude)
    return magnitude


#: The magnitude bits a narrow signed store keeps, and the bits an unsigned
#: store keeps.
_STORE_BITS = {
    DataFormat.Int16: 15,
    DataFormat.Int8: 7,
    DataFormat.UInt16: 16,
    DataFormat.UInt8: 8,
}


def _store_rule(values: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
    """What a Dest holding `dest_format` keeps of LReg values stored into it.

    A float below the normal range is zero. Float16_b keeps the top 16 bits
    of the fp32, which truncates, and Float16 narrows toward zero too. Int32
    keeps the value. A narrower signed integer keeps the sign and the low bits
    of the magnitude, and an unsigned one keeps the low bits.
    """
    if dest_format == DataFormat.Float32:
        return flush_to_zero(values)
    if dest_format == DataFormat.Float16_b:
        return _to_bf16(flush_to_zero(values), nearest=False)
    if dest_format == DataFormat.Float16:
        return to_fp16_toward_zero(flush_to_zero(values)).to(torch.float64)
    if dest_format == DataFormat.Int32:
        return values
    width = _STORE_BITS[dest_format]
    if dest_format in (DataFormat.Int16, DataFormat.Int8):
        return torch.sign(values) * torch.remainder(values.abs(), 2**width)
    return torch.remainder(values, 2**width)


class Dst:
    """Dest as the Vector Unit reaches it: rows of 16 values, all in one
    format, from row 0 of bank 0.

    The golden's other units keep a Dest tile as a tensor, so `write_values`
    and `read_values` translate at the boundary, laying a tile out as the
    unpacker or the FPU leaves it and reading it back as the packer does.
    """

    ROWS = 1024
    COLUMNS = 16

    def __init__(self) -> None:
        self.values = torch.zeros((self.ROWS, self.COLUMNS), dtype=torch.float64)
        self.format: Optional[DataFormat] = None

    @classmethod
    def _rows(cls, count: int) -> torch.Tensor:
        if count % cls.COLUMNS:
            raise ValueError(
                f"{count} datums is not a whole number of {cls.COLUMNS}-wide "
                f"Dst rows"
            )
        return torch.arange(count // cls.COLUMNS)

    def write_values(
        self, values: torch.Tensor, dest_format: DataFormat, row: int = 0
    ) -> None:
        """Lay a tile of Dest values holding `dest_format` from `row`."""
        flat = values.reshape(-1)
        rows = row + self._rows(flat.numel())
        self.values[rows] = flat.to(torch.float64).reshape(-1, self.COLUMNS)
        self.format = dest_format

    def read_values(
        self, dest_format: DataFormat, count: int, row: int = 0
    ) -> torch.Tensor:
        """`count` datums from `row`, as Dest values of `dest_format`, which
        has to be the format the last store left."""
        if dest_format != self.format:
            raise ValueError(f"Dest holds {self.format}, not {dest_format}")
        flat = self.values[row + self._rows(count)].reshape(-1)
        return _as_format(flat, dest_format)


def _as_format(values: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
    """Register values in the dtype of `fmt`. Exact, as every store into a
    register holding `fmt` keeps no more than it holds."""
    if fmt == DataFormat.Float16_b:
        return values.to(torch.bfloat16)
    return values.to(format_dict[fmt])


class SrcSBank:
    """SrcS as the Vector Unit reaches it: a bank of 24 rows of 16 values, or
    12 rows of a 32-bit format, and the format record the unpacker leaves.

    A tile passes through SrcS one slice at a time. Here every slice of it
    sits in a bank of its own, ``values[slice]``, so that the passes of the
    whole tile run side by side.
    """

    ROWS = 24
    COLUMNS = 16

    def __init__(self, slices: int, srcs_format: DataFormat) -> None:
        self.values = torch.zeros(
            (slices, self.ROWS, self.COLUMNS), dtype=torch.float64
        )
        self.format = srcs_format

    @property
    def slices(self) -> int:
        """The banks side by side, one per slice of the tile."""
        return self.values.shape[0]

    @property
    def rows(self) -> int:
        """The rows a bank holds of its format."""
        return self.ROWS // 2 if self.format in _32_BIT_FORMATS else self.ROWS

    def _check_rows(self, row: int, slice_rows: int) -> None:
        if row < 0 or row + slice_rows > self.rows:
            raise ValueError(
                f"rows {row} to {row + slice_rows - 1} are outside a SrcS bank "
                f"of {self.rows} rows of {self.format}"
            )

    def write_values(self, values: torch.Tensor, row: int, slice_rows: int) -> None:
        """Lay a tile out across the banks, `slice_rows` rows of each from
        `row`, as the unpacker leaves one slice at a time."""
        self._check_rows(row, slice_rows)
        self.values[:, row : row + slice_rows] = values.to(torch.float64).reshape(
            self.slices, slice_rows, self.COLUMNS
        )

    def read_values(self, row: int, slice_rows: int) -> torch.Tensor:
        """`slice_rows` rows of each bank from `row`, as one tile of the
        bank's format, as the packer reads one slice at a time."""
        self._check_rows(row, slice_rows)
        flat = self.values[:, row : row + slice_rows].reshape(-1)
        return _as_format(flat, self.format)


class VectorUnit:
    """The Vector Unit's state, with its instructions as methods.

    The state is LReg[17][32], the per-lane flags and LaneConfig, of which
    only the fields in `LaneConfig` are modelled. The flag stack, the PRNG and
    LoadMacroConfig are not modelled at all, so an instruction that would need
    them raises.

    Every tensor has a leading dimension of `passes`: pass p is the unit as
    the kernel's loop finds it on its p-th trip, with its own Dst address. That
    is exact only for a loop body that carries nothing from one trip to the
    next and whose trips touch disjoint Dst cells, which the op that builds the
    unit has to ensure. On `srcs`, the passes split evenly over its banks, in
    order.

    Instruction arguments follow the ``TT_SFP*`` macros of the ISA, in order.
    """

    def __init__(self, dst: Dst, passes: int, srcs: Optional[SrcSBank] = None) -> None:
        self.dst = dst
        self.srcs = srcs
        self.passes = passes
        if srcs is not None and passes % srcs.slices:
            raise ValueError(
                f"{passes} passes do not split evenly over {srcs.slices} SrcS banks"
            )
        shape = (passes, LANES)
        self.lreg = torch.zeros((17,) + shape, dtype=torch.float64)
        self.lreg[8] = _to_fp32(torch.tensor(0.8373, dtype=torch.float64))
        self.lreg[10] = 1.0
        for vd, value in _CONFIG_DEFAULTS.items():
            self.lreg[vd] = value
        self.lreg[15] = (_LANE * 2).to(torch.float64)
        self.lane_flags = torch.zeros(shape, dtype=torch.bool)
        self.use_lane_flags = torch.zeros(shape, dtype=torch.bool)
        self.lane_config = torch.zeros(shape, dtype=torch.int64)
        # The lanes of LReg[0] to LReg[7] holding a float Dest's bits, which
        # only an opaque load leaves and only SFPSWAP and SFPTRANSP move.
        self.dest_bits = torch.zeros((8,) + shape, dtype=torch.bool)

    def lane_enabled(self) -> torch.Tensor:
        """IsLaneEnabled, for every pass and lane."""
        return ~self.use_lane_flags | self.lane_flags

    def _write(
        self,
        vd: int,
        value: torch.Tensor,
        lanes: torch.Tensor,
        dest_bits: Union[bool, torch.Tensor] = False,
    ) -> None:
        """LReg[VD] = `value` in `lanes`, which hold a float Dest's bits where
        `dest_bits` says. LReg[8] to LReg[11] are read-only."""
        if vd >= 12:
            raise ValueError(
                f"a write to LReg[{vd}] goes to LoadMacroConfig, which is not modelled"
            )
        if vd < 8:
            self.lreg[vd] = torch.where(lanes, value, self.lreg[vd])
            self.dest_bits[vd] = torch.where(lanes, dest_bits, self.dest_bits[vd])

    # ------------------------------------------------------------------
    # Dst and SrcS access
    # ------------------------------------------------------------------

    def _cells(self, mode: Mod0, addr: torch.Tensor, reg: SfpuReg, name: str):
        """The register `reg`, the format of `mode` in it, and the cell each
        lane of each pass reaches at `addr`: four rows of 8 lanes, on the even
        or the odd columns as bit 1 of the address says.

        The format is the one the register holds, which a load has to read
        and a store into SrcS has to keep, as converting between formats is
        not modelled.
        """
        reg = SfpuReg(reg)
        if reg == SfpuReg.SRCS:
            if self.srcs is None:
                raise ValueError(f"{name} of SrcS on a unit given no SrcS")
            held = self.srcs.format
        else:
            held = self.dst.format
        mode = Mod0(mode)
        if mode == Mod0.SRCB:
            fmt = held
        elif mode in _MODE_FORMAT:
            fmt = _MODE_FORMAT[mode]
        else:
            raise ValueError(f"{name} in mode {mode.name} is not modelled")
        if addr.numel() != self.passes:
            raise ValueError(
                f"{name} needs one address per pass, {self.passes}, got "
                f"{addr.numel()}"
            )
        addr = addr.reshape(-1, 1)
        rows = (addr & ~3) + _LANE // 8
        columns = (_LANE & 7) * 2 + ((addr >> 1) & 1)
        if reg == SfpuReg.SRCS:
            if fmt != held:
                raise ValueError(
                    f"{name} of {fmt} from a SrcS holding {held} is not modelled"
                )
            if bool((addr >= self.srcs.rows).any()):
                raise ValueError(
                    f"{name} past SrcS row {self.srcs.rows - 1} of {held} is "
                    f"undefined"
                )
            bank = torch.arange(self.passes).reshape(-1, 1) // (
                self.passes // self.srcs.slices
            )
            cells = torch.broadcast_tensors(bank, rows, columns)
            return self.srcs.values, fmt, cells
        if fmt in _32_BIT_FORMATS and bool((addr >= 512).any()):
            raise ValueError(f"{name} past Dst32b row 511 is undefined")
        return self.dst.values, fmt, (rows, columns)

    def sfpload(
        self, vd: int, mod0: Mod0, addr: torch.Tensor, reg: SfpuReg = SfpuReg.DST
    ) -> None:
        """SFPLOAD from Dst or SrcS, each pass at its own address.

        `addr` is the whole address, the immediate plus the RWC and the base
        offsets, which the op works out. The mode has to read the format the
        register holds, as reading one format as another is not modelled,
        except in the modes that move a float Dest's bits opaquely.
        """
        values, fmt, cells = self._cells(mod0, addr, reg, "SFPLOAD")
        if self._opaque(mod0, reg):
            value = values[cells]
            if self.dst.format == DataFormat.Float16_b:
                value = _bf16_bits(value)
            self._write(vd, value, self.lane_enabled(), dest_bits=True)
            return
        if reg == SfpuReg.DST and fmt != self.dst.format:
            raise ValueError(
                f"SFPLOAD of {fmt} from a Dest holding {self.dst.format} "
                f"is not modelled"
            )
        self._write(vd, values[cells], self.lane_enabled())

    def _opaque(self, mod0: Mod0, reg: SfpuReg) -> bool:
        """Whether `mod0` moves the bits of the float Dest opaquely."""
        return reg == SfpuReg.DST and (Mod0(mod0), self.dst.format) in _OPAQUE_MODES

    def _holds_dest_bits(self, vd: int, lanes: torch.Tensor) -> bool:
        """Whether LReg[VD] holds a float Dest's bits in all of `lanes`, or in
        none of them."""
        if vd >= 8:
            return False
        held = self.dest_bits[vd][lanes]
        if bool(held.any()) and not bool(held.all()):
            raise ValueError(
                f"LReg[{vd}] holds Dest bits in some lanes and values in others"
            )
        return bool(held.any())

    def sfpstore(
        self, vd: int, mod0: Mod0, addr: torch.Tensor, reg: SfpuReg = SfpuReg.DST
    ) -> None:
        """SFPSTORE to Dst or SrcS, each pass at its own address. Dest then
        holds the format of the mode, except when the mode moves a float Dest's
        bits opaquely and the LReg holds bits an opaque load took from it,
        which go back as they came and leave Dest's format as it was."""
        values, fmt, cells = self._cells(mod0, addr, reg, "SFPSTORE")
        if fmt is None:
            raise ValueError("SFPSTORE in mode SRCB of a Dest holding no format")
        lanes = self.lane_enabled()
        if self._opaque(mod0, reg) and self._holds_dest_bits(vd, lanes):
            value = self.lreg[vd]
            if self.dst.format == DataFormat.Float16_b:
                value = _from_bf16_bits(value)
            values[tuple(cell[lanes] for cell in cells)] = value[lanes]
            return
        value = _store_rule(self.lreg[vd], fmt)
        values[tuple(cell[lanes] for cell in cells)] = value[lanes]
        if reg == SfpuReg.DST:
            self.dst.format = fmt

    # ------------------------------------------------------------------
    # Immediates and configuration
    # ------------------------------------------------------------------

    def sfploadi(self, vd: int, value: float) -> None:
        """SFPLOADI, or the pair of them that builds a 32-bit constant:
        LReg[VD] = `value`, an int or an fp32."""
        self._write(vd, torch.full_like(self.lreg[0], value), self.lane_enabled())

    def sfpconfig(self, imm16: int, vd: int, mod1: ConfigMod1) -> None:
        """SFPCONFIG of LReg[11] to LReg[14], or of LaneConfig.

        Lane i takes lane ``i & 7`` of LReg[0] and the flags of lane ``i & 7``,
        so every group of 8 lanes is written alike.
        """
        mod1 = ConfigMod1(mod1)
        source = _LANE & 7
        lanes = ~(self.use_lane_flags[:, source] & ~self.lane_flags[:, source])
        if vd == 15:
            self._config_lanes(imm16, mod1, source, lanes)
            return
        if not 11 <= vd <= 14 or mod1 not in (0, ConfigMod1.IMM16_IS_VALUE):
            raise ValueError(f"SFPCONFIG of VD={vd} with mod1={mod1!r} is not modelled")
        if mod1 & ConfigMod1.IMM16_IS_VALUE:
            value = torch.full_like(self.lreg[vd], _CONFIG_DEFAULTS[vd])
        else:
            value = self.lreg[0][:, source]
        self.lreg[vd] = torch.where(lanes, value, self.lreg[vd])

    def _config_lanes(
        self, imm16: int, mod1: ConfigMod1, source: torch.Tensor, lanes: torch.Tensor
    ) -> None:
        """SFPCONFIG of LaneConfig: set it, or OR, AND or XOR into it, from
        `imm16` or from LReg[0]."""
        if mod1 & ConfigMod1.IMM16_IS_LANE_MASK:
            raise ValueError("SFPCONFIG with IMM16_IS_LANE_MASK is not modelled")
        if mod1 & ConfigMod1.IMM16_IS_VALUE:
            value = torch.full_like(self.lane_config, imm16)
        else:
            value = self.lreg[0][:, source].to(torch.int64)
        logic = mod1 & (ConfigMod1.BITWISE_OR | ConfigMod1.BITWISE_AND)
        if logic == ConfigMod1.BITWISE_OR:
            value = self.lane_config | value
        elif logic == ConfigMod1.BITWISE_AND:
            value = self.lane_config & value
        elif logic:
            value = self.lane_config ^ value
        value = torch.where(lanes, value, self.lane_config)
        known = int(LaneConfig.ENABLE_DEST_INDEX)
        if bool((value & ~known).any()):
            raise ValueError(
                "LaneConfig fields other than ENABLE_DEST_INDEX are not modelled"
            )
        self.lane_config = value

    def sfpencc(self, imm12: int, mod1: EnccMod1) -> None:
        """SFPENCC, in Quasar's two-operand form: set or flip whether lanes
        follow their flags, then set every lane's flag."""
        mod1 = int(mod1)
        if (mod1 & 4) or (mod1 & 3) == 3 or imm12 > 3:
            raise ValueError(f"SFPENCC({imm12}, {mod1}) is not modelled")
        if mod1 & EnccMod1.EI:
            self.use_lane_flags = torch.full_like(self.use_lane_flags, bool(imm12 & 1))
        elif mod1 & EnccMod1.EC:
            self.use_lane_flags = ~self.use_lane_flags
        flag = bool(imm12 & 2) if mod1 & EnccMod1.RI else True
        self.lane_flags = torch.full_like(self.lane_flags, flag)

    # ------------------------------------------------------------------
    # Moves and comparisons
    # ------------------------------------------------------------------

    def sfpmov(self, vc: int, vd: int, mod1: MovMod1) -> None:
        """SFPMOV from another LReg, optionally negated or into every lane."""
        mod1 = int(mod1)
        if mod1 & 4 or mod1 & MovMod1.FROM_SPECIAL:
            raise ValueError(f"SFPMOV with mod1={mod1} is not modelled")
        value = self.lreg[vc]
        if mod1 & MovMod1.NEGATE:
            value = -value
        lanes = self.lane_enabled()
        if mod1 == MovMod1.ALL_LANES_ENABLED:
            lanes = torch.ones_like(lanes)
        self._write(vd, value, lanes)

    def sfpsetcc(self, imm12: int, vc: int, mod1: SetccMod1) -> None:
        """SFPSETCC, in Quasar's form: the lane flags from LReg[VC] compared
        with 0 as a 32-bit integer, so a -0.0 is not zero unless bit 11 of
        `imm12` says so. Lanes that do not follow their flags clear them."""
        mod1 = SetccMod1(mod1)
        c = self.lreg[vc]
        negative = torch.signbit(c)
        is_zero = c == 0
        if not imm12 & 0x800:
            is_zero = is_zero & ~negative
        if mod1 == SetccMod1.CLEAR:
            flags = torch.zeros_like(is_zero)
        elif mod1 == SetccMod1.IMM_BIT0:
            flags = torch.full_like(is_zero, bool(imm12 & 1))
        else:
            flags = {
                SetccMod1.LREG_LT0: negative,
                SetccMod1.LREG_NE0: ~is_zero,
                SetccMod1.LREG_GTE0: ~negative,
                SetccMod1.LREG_EQ0: is_zero,
            }[mod1]
        flags = flags & self.use_lane_flags
        self.lane_flags = torch.where(self.lane_enabled(), flags, self.lane_flags)

    def sfpabs(self, vc: int, vd: int, mod1: AbsMod1) -> None:
        """SFPABS. The integer form saturates -2**31 to 2**31 - 1."""
        value = self.lreg[vc].abs()
        if AbsMod1(mod1) == AbsMod1.INT:
            value = value.clamp(max=_INT32_MAX)
        self._write(vd, value, self.lane_enabled())

    def sfpmad(self, va: int, vb: int, vc: int, vd: int, mod1: MadMod1) -> None:
        """SFPMAD: LReg[VD] = LReg[VA] * LReg[VB] + LReg[VC], with the MAD
        sub-unit's rounding (`_mad`). SFPMUL is the same instruction with VC 9,
        and SFPADD with VA 10, which holds 1.0."""
        mod1 = MadMod1(mod1)
        if mod1 & (MadMod1.INDIRECT_VA | MadMod1.INDIRECT_VD):
            raise ValueError("SFPMAD with an indirect VA or VD is not modelled")
        a, b, c = (self.lreg[v] for v in (va, vb, vc))
        if mod1 & MadMod1.NEGATE_VA:
            a = -a
        if mod1 & MadMod1.NEGATE_VC:
            c = -c
        self._write(vd, _mad(a, b, c), self.lane_enabled())

    sfpmul = sfpmad
    sfpadd = sfpmad

    def sfpaddi(self, imm16: int, vd: int, mod1: int = 0) -> None:
        """SFPADDI: LReg[VD] += the BF16 `imm16`, as SFPMAD does it."""
        if mod1:
            raise ValueError(f"SFPADDI with mod1={mod1} is not modelled")
        self._write(
            vd, _mad(_bf16_immediate(imm16), 1.0, self.lreg[vd]), self.lane_enabled()
        )

    def sfpmuli(self, imm16: int, vd: int, mod1: int = 0) -> None:
        """SFPMULI: LReg[VD] *= the BF16 `imm16`, as SFPMAD does it. On
        Quasar a zero result keeps the sign of the product."""
        if mod1:
            raise ValueError(f"SFPMULI with mod1={mod1} is not modelled")
        self._write(
            vd, _mad(self.lreg[vd], _bf16_immediate(imm16)), self.lane_enabled()
        )

    def sfpiadd(self, imm12: int, vc: int, vd: int, mod1: IaddMod1) -> None:
        """SFPIADD: LReg[VD] = LReg[VC] + LReg[VD], or LReg[VC] - LReg[VD],
        or LReg[VC] plus the signed `imm12`, wrapping as a 32-bit integer.
        Unless told not to, it sets the lane flags where the result is
        negative, or with CC_GTE0 where it is not."""
        mod1 = IaddMod1(mod1)
        c = self.lreg[vc]
        subtract = bool(mod1 & IaddMod1.ARG_2SCOMP_LREG_DST)
        if mod1 & IaddMod1.ARG_IMM:
            other = torch.full_like(c, imm12 - 4096 if imm12 & 0x800 else imm12)
        else:
            other = self.lreg[vd]
        result = _wrap_int32(c - other if subtract else c + other)
        lanes = self.lane_enabled()
        self._write(vd, result, lanes)
        if vd >= 8:
            return
        flags = self.lane_flags if mod1 & IaddMod1.CC_NONE else result < 0
        if mod1 & IaddMod1.CC_GTE0:
            flags = ~flags
        self.lane_flags = torch.where(lanes, flags, self.lane_flags)

    def _bitwise(self, vc: int, vd: int, op: Callable) -> None:
        """LReg[VD] = `op` of the 32-bit words of LReg[VD] and LReg[VC]."""
        word = op(_word(self.lreg[vd]), _word(self.lreg[vc]))
        self._write(vd, _from_word(word), self.lane_enabled())

    def sfpand(self, vc: int, vd: int) -> None:
        """SFPAND, in Quasar's form: LReg[VD] &= LReg[VC], on the two's
        complement words of integers."""
        self._bitwise(vc, vd, torch.bitwise_and)

    def sfpor(self, vc: int, vd: int) -> None:
        """SFPOR, in Quasar's form: LReg[VD] |= LReg[VC]."""
        self._bitwise(vc, vd, torch.bitwise_or)

    def sfpxor(self, vc: int, vd: int) -> None:
        """SFPXOR, in Quasar's form: LReg[VD] ^= LReg[VC]."""
        self._bitwise(vc, vd, torch.bitwise_xor)

    def sfpshft(self, imm12: int, vc: int, vd: int, mod1: ShftMod1) -> None:
        """SFPSHFT of the word of LReg[VD], left by a positive amount and
        right by a negative one, logical unless `mod1` says arithmetic. The
        amount is LReg[VC], or the signed `imm12`. On Quasar a shift of 32 or
        more places leaves 0, or -1 for an arithmetic shift of a negative."""
        mod1 = ShftMod1(mod1)
        if mod1 & ShftMod1.ARG_IMM_USE_VC:
            raise ValueError("SFPSHFT of LReg[VC] by an immediate is not modelled")
        x = _word(self.lreg[vd])
        if mod1 & ShftMod1.ARG_IMM:
            amount = torch.full_like(x, imm12 - 4096 if imm12 & 0x800 else imm12)
        else:
            amount = self.lreg[vc].to(torch.int64)
        right = (-amount).clamp(0, 32)
        if mod1 & ShftMod1.ARITHMETIC:
            # Two's complement, so an arithmetic shift is a floor division.
            shifted_right = _word(
                torch.div(_from_word(x), torch.exp2(right.to(torch.float64))).floor()
            )
        else:
            shifted_right = x >> right.clamp(max=31)
            shifted_right = torch.where(right >= 32, 0, shifted_right)
        shifted_left = (x << amount.clamp(0, 31)) & 0xFFFFFFFF
        shifted_left = torch.where(amount >= 32, 0, shifted_left)
        word = torch.where(amount >= 0, shifted_left, shifted_right)
        self._write(vd, _from_word(word), self.lane_enabled())

    def sfpgt(self, vc: int, vd: int, mod1: GtMod1) -> None:
        """SFPGT: whether LReg[VC] is smaller than LReg[VD]. A NaN is
        unordered, and -0 equals +0."""
        mod1 = int(mod1)
        if mod1 & GtMod1.MUTATE_STACK:
            raise ValueError("SFPGT on the flag stack is not modelled")
        smaller = self.lreg[vc] < self.lreg[vd]
        lanes = self.lane_enabled()
        if mod1 & GtMod1.SET_VD:
            self._write(vd, torch.where(smaller, -1.0, 0.0), lanes)
        if mod1 & GtMod1.SET_CC:
            self.lane_flags = torch.where(lanes, smaller, self.lane_flags)

    def sfpswap(self, imm12: int, vc: int, vd: int, mod1: SwapMod1) -> None:
        """SFPSWAP: swap LReg[VC] and LReg[VD], or with VEC_MIN_MAX leave the
        larger in VC and the smaller in VD. Bit 0 of `imm12` compares as fp32
        rather than as two's complement, which on values is the same
        comparison: a NaN is unordered, so it never moves, and -0 equals +0.

        In a lane with LaneConfig's ENABLE_DEST_INDEX set, the swap moves
        LReg[4 + (VC & 3)] and LReg[4 + (VD & 3)] with the values, which
        carries an index beside each value, and writes VC or VD only if it is
        one of LReg[0] to LReg[3]."""
        mode = SwapMod1(mod1)
        c, d = self.lreg[vc].clone(), self.lreg[vd].clone()
        lanes = self.lane_enabled()
        if mode == SwapMod1.VEC_MIN_MAX:
            lanes = lanes & (c < d)
        tracked = (self.lane_config & LaneConfig.ENABLE_DEST_INDEX) != 0
        index_c, index_d = 4 + (vc & 3), 4 + (vd & 3)
        moved_c, moved_d = self.lreg[index_c].clone(), self.lreg[index_d].clone()
        bits = self.dest_bits.clone()
        self._write(vc, d, lanes & (~tracked | (vc < 4)), self._bits(bits, vd))
        self._write(vd, c, lanes & (~tracked | (vd < 4)), self._bits(bits, vc))
        self._write(index_c, moved_d, lanes & tracked, bits[index_d])
        if vd < 8:
            self._write(index_d, moved_c, lanes & tracked, bits[index_c])

    @staticmethod
    def _bits(bits: torch.Tensor, vd: int) -> Union[bool, torch.Tensor]:
        """The Dest-bits lanes of LReg[VD], none past LReg[7]."""
        return bits[vd] if vd < 8 else False

    def sfptransp(self) -> None:
        """SFPTRANSP: in LReg[0..3] and in LReg[4..7], row i of register j
        trades places with row j of register i, column by column."""
        lanes = self.lane_enabled()

        def transposed(regs: torch.Tensor) -> torch.Tensor:
            block = regs.clone().reshape(4, self.passes, 4, 8)
            return block.transpose(0, 2).reshape(4, self.passes, LANES)

        for base in (0, 4):
            moved = transposed(self.lreg[base : base + 4])
            bits = transposed(self.dest_bits[base : base + 4])
            for i in range(4):
                self._write(base + i, moved[i], lanes, bits[i])

    def sfpshft2(self, imm12: int, vc: int, vd: int, mod1: Shft2Mod1) -> None:
        """SFPSHFT2: LReg[VD] = LReg[VC] with each row of 8 lanes rotated one
        lane right, the last lane wrapping to the first."""
        mode = Shft2Mod1(mod1)
        if mode != Shft2Mod1.SUBVEC_SHFLROR1:
            raise ValueError(f"SFPSHFT2 in mode {mode.name} is not modelled")
        rows = self.lreg[vc].reshape(self.passes, 4, 8)
        rotated = torch.roll(rows, shifts=1, dims=2).reshape(self.passes, LANES)
        self._write(vd, rotated, self.lane_enabled())

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def sfpnonlinear(self, vc: int, vd: int, mod1: NonlinearMod1) -> None:
        """SFPNONLINEAR: the ReLU, reciprocal and exponential as
        `nonlinear_relu`, `nonlinear_recip` and `nonlinear_exp` give them."""
        mode = NonlinearMod1(mod1)
        x = self.lreg[vc]
        if mode == NonlinearMod1.RELU:
            value = nonlinear_relu(x)
        elif mode == NonlinearMod1.RECIP:
            value = nonlinear_recip(x)
        elif mode == NonlinearMod1.EXP:
            value = nonlinear_exp(x)
        else:
            raise ValueError(f"SFPNONLINEAR {mode.name} is not modelled")
        self._write(vd, value, self.lane_enabled())

    def sfpcast(self, vc: int, vd: int, mod1: CastMod1) -> None:
        """SFPCAST between integers and fp32.

        The two integer forms are the same value, so converting between them
        only saturates -2**31. fp32 to an integer rounds to nearest even and
        saturates, and a NaN becomes the largest magnitude.
        """
        mode = CastMod1(mod1)
        if mode in (CastMod1.SM32_TO_FP32_STOCH, CastMod1.FP32_TO_SM32_STOCH):
            raise ValueError("a stochastic SFPCAST needs the PRNG, not modelled")
        c = self.lreg[vc]
        if mode == CastMod1.SM32_TO_FP32_RNE:
            d = _to_fp32(c)
        elif mode == CastMod1.SM32_TO_INT32:
            d = c
        elif mode == CastMod1.INT32_TO_SM32:
            d = c.clamp(min=-_INT32_MAX)
        else:
            d = _to_int(
                c, _INT32_MAX, keeps_sign=True, nearest=True, nan_magnitude=_INT32_MAX
            )
        self._write(vd, d, self.lane_enabled())

    def sfpstochrnd(
        self,
        rounding_mode: RoundingMode,
        imm5: int,
        vb: int,
        vc: int,
        vd: int,
        mod1: StochRndMod1,
        *,
        use_imm5: bool = False,
    ) -> None:
        """SFP_STOCH_RND, all three flavours, with deterministic rounding.

        fp32 to Float16_b precision flushes a result below the normal range to
        zero. fp32 to an integer rounds and saturates the magnitude, keeps the
        sign for a signed format, and takes a NaN to zero. An integer narrows to
        8 bits the same way after a right shift, by LReg[VB] or, with
        `use_imm5` (bit 3 of the instruction's Mod1 field), by `imm5`.
        """
        rounding = RoundingMode(rounding_mode)
        if rounding not in (RoundingMode.NEAREST, RoundingMode.ZERO):
            raise ValueError("a stochastic SFPSTOCHRND needs the PRNG, not modelled")
        mode = StochRndMod1(mod1)
        nearest = rounding == RoundingMode.NEAREST
        c = self.lreg[vc]
        if mode == StochRndMod1.FP32_TO_FP16A:
            raise ValueError("SFPSTOCHRND to FP16A is not modelled")
        if mode == StochRndMod1.FP32_TO_FP16B:
            value = flush_to_zero(_to_bf16(c, nearest))
        else:
            if mode in (StochRndMod1.INT32_TO_UINT8, StochRndMod1.INT32_TO_INT8):
                shift = torch.full_like(c, imm5 & 31) if use_imm5 else self.lreg[vb]
                c = c / torch.exp2(shift.remainder(32))
            max_magnitude, keeps_sign = _NARROW_INT[mode]
            value = _to_int(c, max_magnitude, keeps_sign=keeps_sign, nearest=nearest)
        self._write(vd, value, self.lane_enabled())


#: The largest magnitude of each SFPSTOCHRND integer narrowing, and whether it
#: keeps the sign.
_NARROW_INT = {
    StochRndMod1.FP32_TO_INT8: (127, True),
    StochRndMod1.FP32_TO_UINT8: (255, False),
    StochRndMod1.FP32_TO_INT16: (32767, True),
    StochRndMod1.FP32_TO_UINT16: (65535, False),
    StochRndMod1.INT32_TO_INT8: (127, True),
    StochRndMod1.INT32_TO_UINT8: (255, False),
}


class Sfpu:
    """The architecture's Vector Unit: a fresh Dst, SrcS and unit per op run."""

    @staticmethod
    def dst() -> Dst:
        """A Dst of zeros, holding no format yet."""
        return Dst()

    @staticmethod
    def srcs(slices: int, srcs_format: DataFormat) -> SrcSBank:
        """A SrcS bank of zeros per slice, holding `srcs_format`."""
        return SrcSBank(slices, srcs_format)

    @staticmethod
    def vector_unit(
        dst: Dst, passes: int, srcs: Optional[SrcSBank] = None
    ) -> VectorUnit:
        """A unit in its reset state, run as `passes` trips of a loop."""
        return VectorUnit(dst, passes, srcs)

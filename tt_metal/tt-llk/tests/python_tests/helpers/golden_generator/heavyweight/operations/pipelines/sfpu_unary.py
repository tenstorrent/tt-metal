# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU unary ops on one tile, on Dest or from one SrcS slot to another, as
the ``ckernel_sfpu_*.h`` kernels of Quasar run them.

``Exp`` is ``ckernel_sfpu_exp.h``: SFPNONLINEAR's exponential, or with a
32-bit result and no APPROXIMATION_MODE the fp32 polynomial path.
``Negative`` is ``ckernel_sfpu_negative.h``: a sign flip, or 0 - x on Int32.
``Abs``, ``Signbit``, ``ZeroComp``, ``Rounding``, ``ReluMin``, ``ReluMax``,
``Lrelu`` and ``Clamp`` are the float kernels of ``ckernel_sfpu_abs.h``,
``ckernel_sfpu_signbit.h``, ``ckernel_sfpu_comp.h``,
``ckernel_sfpu_rounding_ops.h``, ``ckernel_sfpu_relu.h`` and
``ckernel_sfpu_clamp.h``, all exact on fp32 values.
``MathFunction`` is every other float unary kernel of the main family, as the
function it approximates, rounded once to fp32.
``UnaryMaxMin`` is ``calculate_unary_max_min``, the larger or smaller of x and
a scalar, on a float or an Int32 Dest.
"""

import struct
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Callable, ClassVar, Dict, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import ApproximationMode, format_dict

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    AbsMod1,
    EnccMod1,
    GtMod1,
    IaddMod1,
    MadMod1,
    Mod0,
    MovMod1,
    NonlinearMod1,
    SetccMod1,
    SfpuReg,
    VectorUnit,
    _mad,
    _to_bf16,
    _to_fp32,
    _wrap_int32,
    flush_to_zero,
    nonlinear_exp,
    nonlinear_relu,
)
from ..chain import SrcS
from ..golden import SfpuModel
from .sfpu import (
    _FLOAT_FORMATS,
    _INT_FORMATS,
    _L0,
    _L1,
    _L2,
    _MEMORY_MODE,
    _ONE,
    _SRCS_OUT,
    _ZERO,
    _read_srcs_out,
    _simplified_store,
    _start,
    _start_srcs,
)

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

# The fp32 constants of _sfpu_exp_fp32_accurate_, as the kernel writes them.
_LOG2_E = 1.442695
_LN2_HIGH = -6.93145752e-1
_LN2_LOW = -1.42860677e-6
_ROUND_SHIFT = 12582912.0  # 2**23 + 2**22
_EXP_POLY = (
    1.37805939e-3,
    8.37312452e-3,
    4.16695364e-2,
    1.66664720e-1,
    4.99999851e-1,
    1.0,
    1.0,
)


def _fp32(value: float) -> torch.Tensor:
    return _to_fp32(torch.tensor(value, dtype=torch.float64))


def exp_fp32_accurate(a: torch.Tensor) -> torch.Tensor:
    """``_sfpu_exp_fp32_accurate_`` on values: every MAD rounded once to fp32.

    j is a / ln2 rounded to the nearest integer by adding and taking away
    2**23 + 2**22, f = a - j * ln2 in two parts, and a degree 6 polynomial in
    f gives exp(f). The result is exp(f) * 2**j, which only moves the exponent,
    and is infinite where that exponent leaves the fp32 range above and zero
    below. A NaN stays NaN, +Inf is +Inf and -Inf is 0.
    """
    a = flush_to_zero(a.to(torch.float64))
    shift = _fp32(_ROUND_SHIFT)
    shifted = _mad(_fp32(_LOG2_E), a, torch.zeros_like(a))
    shifted = _mad(1.0, shifted, shift.expand_as(a))
    j = _mad(1.0, shifted, (-shift).expand_as(a))
    f = _mad(j, _fp32(_LN2_HIGH), a)
    f = _mad(j, _fp32(_LN2_LOW), f)
    r = _fp32(_EXP_POLY[0]).expand_as(a)
    for coefficient in _EXP_POLY[1:]:
        r = _mad(r, f, _fp32(coefficient).expand_as(a))
    finite = torch.isfinite(j)
    biased = torch.floor(torch.log2(r.abs())) + 127
    exponent = biased + torch.where(finite, j, 0.0)
    scaled = r * torch.exp2(torch.where(finite, j, 0.0))
    result = torch.where(exponent < 1, 0.0, scaled)
    result = torch.where(exponent >= 255, a * float("inf"), result)
    result = torch.where(a == float("inf"), float("inf"), result)
    result = torch.where(a == -float("inf"), 0.0, result)
    return torch.where(torch.isnan(a), float("nan"), result)


@dataclass(frozen=True)
class Exp:
    """``op::Exp``: e**x in place on one Dest tile, or from SrcS slot 0 to the
    output slot.

    With APPROXIMATION_MODE, or a 16-bit result, it is SFPNONLINEAR's
    exponential, whose table is not modelled (`nonlinear_exp`). Without it, a
    32-bit result takes the fp32 polynomial (`exp_fp32_accurate`), which
    Granular computes on the loaded register as values, as its integer
    exponent arithmetic is outside the values model. Modelled for Float32 and
    Float16_b.
    """

    approx: ApproximationMode = ApproximationMode.No
    inputs: ClassVar[int] = 1

    @property
    def runs_on_sfpu(self) -> bool:
        """Always."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    def _accurate(self, fmt: DataFormat) -> bool:
        return self.approx == ApproximationMode.No and fmt == DataFormat.Float32

    def _values(self, x: torch.Tensor, fmt: DataFormat) -> torch.Tensor:
        if self._accurate(fmt):
            return exp_fp32_accurate(x)
        return nonlinear_exp(flush_to_zero(x.to(torch.float64)))

    def _vu_exp(self, vu: VectorUnit, fmt: DataFormat) -> None:
        """The op on the register the kernel loaded, LReg[0]."""
        if self._accurate(fmt):
            value = exp_fp32_accurate(vu.lreg[_L0])
            vu._write(_L0, value, vu.lane_enabled())  # pylint: disable=protected-access
        else:
            vu.sfpnonlinear(_L0, _L0, NonlinearMod1.EXP)

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """e**x of one Dest tile holding `dest_format`, as the new Dest."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"an exp on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            return _simplified_store(
                self._values(dest_values, dest_format), dest_format
            )
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, "exp")
        vu.sfpload(_L0, Mod0.SRCB, addr)
        self._vu_exp(vu, dest_format)
        vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())

    def apply_srcs(
        self,
        blocks: "DataTransferBlocks",
        inputs: Sequence[torch.Tensor],
        srcs_format: DataFormat,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """e**x of the tile in SrcS slot 0, as the output slot holds it."""
        (values,) = inputs
        if srcs_format not in _FLOAT_FORMATS:
            raise ValueError(f"an exp of a {srcs_format} SrcS is not modelled")
        if model == SfpuModel.Simplified:
            return _simplified_store(self._values(values, srcs_format), srcs_format)
        srcs, vu, addr = _start_srcs(blocks, inputs, srcs_format)
        mode = _MEMORY_MODE[srcs_format]
        vu.sfpload(_L0, mode, addr(SrcS(0)), SfpuReg.SRCS)
        self._vu_exp(vu, srcs_format)
        vu.sfpstore(_L0, mode, addr(_SRCS_OUT), SfpuReg.SRCS)
        return _read_srcs_out(srcs)


@dataclass(frozen=True)
class Negative:
    """``_calculate_negative_`` in place on one Dest tile: SFPMOV with the sign
    flipped, so -0.0 and a NaN's sign flip too. On an Int32 Dest it is
    ``_calculate_negative_int_``, 0 - x as a 32-bit integer, which leaves
    -2**31 as it is."""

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
        """-x of one Dest tile holding `dest_format`, as the new Dest."""
        integer = dest_format == DataFormat.Int32
        if dest_format not in _FLOAT_FORMATS and not integer:
            raise ValueError(f"a negative on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            x = dest_values.to(torch.float64)
            if integer:
                return _wrap_int32(-x).to(torch.int32)
            return _simplified_store(-x, dest_format)
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, "negative")
        if integer:
            vu.sfpload(_L0, Mod0.INT32, addr)
            vu.sfpiadd(0, _ZERO, _L0, IaddMod1.ARG_2SCOMP_LREG_DST | IaddMod1.CC_NONE)
            vu.sfpstore(_L0, Mod0.INT32, addr)
        else:
            vu.sfpload(_L0, Mod0.SRCB, addr)
            vu.sfpmov(_L0, _L0, MovMod1.NEGATE)
            vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())


#: LReg[11], which the harness boot sets to -1.0.
_NEG_ONE = 11


def _fp32_bits(bits: int) -> float:
    """The fp32 value of a 32-bit pattern, as a kernel passes a constant."""
    return struct.unpack("<f", struct.pack("<I", bits))[0]


class _FloatDestOp:
    """The plumbing of the float ops below: one load of the tile into
    LReg[0] in mode SRCB, the op's instructions, and one store of the
    register `_result` names. Modelled for Float32 and Float16_b."""

    _result: ClassVar[int] = _L0
    #: Whether the op also runs on an integer Dest, as an integer compare.
    _integer: ClassVar[bool] = False

    @property
    def runs_on_sfpu(self) -> bool:
        """Always."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    def values(self, x: torch.Tensor) -> torch.Tensor:
        """The op on fp32 values as SFPLOAD leaves them."""
        raise NotImplementedError

    def instructions(self, vu: VectorUnit) -> None:
        """The op on LReg[0], leaving the result in `_result`."""
        raise NotImplementedError

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The op on one Dest tile holding `dest_format`, as the new Dest."""
        if self._integer and dest_format in _INT_FORMATS:
            # 0 or 1 of an integer compare, the same in both models.
            result = self.values(dest_values.to(torch.int64))
            return result.to(format_dict[dest_format])
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(
                f"{type(self).__name__} on a {dest_format} Dest is not modelled"
            )
        if model == SfpuModel.Simplified:
            x = dest_values.to(torch.float64)
            return _simplified_store(flush_to_zero(self.values(x)), dest_format)
        name = type(self).__name__.lower()
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, name)
        vu.sfpload(_L0, Mod0.SRCB, addr)
        self.instructions(vu)
        vu.sfpstore(self._result, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())


def _write_values(vu: VectorUnit, op: _FloatDestOp) -> None:
    """LReg[0] = the op's values of LReg[0], for a step on the bits of the
    word, which is outside the values model."""
    vu._write(  # pylint: disable=protected-access
        _L0, op.values(vu.lreg[_L0]), vu.lane_enabled()
    )


@dataclass(frozen=True)
class Abs(_FloatDestOp):
    """``calculate_abs``: SFPABS, which clears the sign, of -0.0 and of a NaN
    too."""

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return x.abs()

    def instructions(self, vu: VectorUnit) -> None:
        vu.sfpabs(_L0, _L0, AbsMod1.FLOAT)


@dataclass(frozen=True)
class Signbit(_FloatDestOp):
    """``calculate_signbit``: the sign bit, shifted down. On a float Dest it
    is cast to 1.0 or 0.0, so -0.0 and a negative NaN give 1.0. The shift is
    on the bits of the word, so Granular computes it on values. On an
    integer Dest it is the integer 1 for a negative value, else 0."""

    _integer: ClassVar[bool] = True

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return torch.signbit(x).to(torch.float64)

    def instructions(self, vu: VectorUnit) -> None:
        _write_values(vu, self)


class ZeroCompare(Enum):
    """The comparison with zero of ``calculate_zero_comp``."""

    EQUAL = auto()
    NOT_EQUAL = auto()
    LESS = auto()
    GREATER = auto()
    LESS_EQUAL = auto()
    GREATER_EQUAL = auto()


@dataclass(frozen=True)
class ZeroComp(_FloatDestOp):
    """``calculate_zero_comp`` on a float Dest: 1.0 where the comparison
    holds, else 0.0.

    The kernel compares the word as an integer, so a value is negative by
    its sign bit and zero by its magnitude. -0.0 is zero, and a NaN is
    nonzero and on the side of its sign. Granular computes it on values for
    the same reason. On an integer Dest the result is the integer 1 or 0.
    """

    compare: ZeroCompare
    _integer: ClassVar[bool] = True

    def values(self, x: torch.Tensor) -> torch.Tensor:
        negative = torch.signbit(x)
        zero = x == 0
        holds = {
            ZeroCompare.EQUAL: zero,
            ZeroCompare.NOT_EQUAL: ~zero,
            ZeroCompare.LESS: negative & ~zero,
            ZeroCompare.GREATER: ~negative & ~zero,
            ZeroCompare.LESS_EQUAL: negative | zero,
            ZeroCompare.GREATER_EQUAL: ~negative | zero,
        }[self.compare]
        return holds.to(torch.float64)

    def instructions(self, vu: VectorUnit) -> None:
        _write_values(vu, self)


class RoundingOp(Enum):
    """The op of ``ckernel_sfpu_rounding_ops.h``."""

    FLOOR = auto()
    CEIL = auto()
    TRUNC = auto()
    FRAC = auto()
    ROUND = auto()


@dataclass(frozen=True)
class Rounding(_FloatDestOp):
    """``_calculate_floor_``, ``_ceil_``, ``_trunc_``, ``_frac_`` and
    ``_round_`` with no decimals, on fp32 values.

    Trunc masks off the fraction bits, which keeps the sign, so -0.5 gives
    -0.0, and an infinity and a NaN pass. Floor takes 1 from the trunc where
    the trunc is larger than x, and ceil adds 1 where it is smaller. Frac is
    x - trunc(x), one MAD. Round is to nearest even below 2**23 in magnitude,
    with the sign of x. Trunc and round work on the bits of the word, so
    Granular computes them on values and the rest with the kernel's
    instructions.
    """

    op: RoundingOp

    @property
    def _result(self) -> int:  # type: ignore[override]
        return _L1 if self.op in (RoundingOp.FLOOR, RoundingOp.CEIL) else _L0

    def values(self, x: torch.Tensor) -> torch.Tensor:
        t = torch.trunc(x)
        if self.op == RoundingOp.TRUNC:
            return t
        if self.op == RoundingOp.FLOOR:
            return torch.where(t > x, _mad(1.0, t, torch.full_like(t, -1.0)), t)
        if self.op == RoundingOp.CEIL:
            return torch.where(x > t, _mad(1.0, t, torch.ones_like(t)), t)
        if self.op == RoundingOp.FRAC:
            return _mad(1.0, x, -t)
        rounded = torch.copysign(torch.round(x.abs()), x)
        return torch.where(x.abs() < 2.0**23, rounded, x)

    def instructions(self, vu: VectorUnit) -> None:
        x = vu.lreg[_L0].clone()
        trunc = torch.trunc(x)
        lanes = vu.lane_enabled()
        if self.op == RoundingOp.ROUND:
            _write_values(vu, self)
            return
        vu._write(_L1, trunc, lanes)  # pylint: disable=protected-access
        if self.op == RoundingOp.TRUNC:
            vu.sfpmov(_L1, _L0, MovMod1(0))
        elif self.op == RoundingOp.FRAC:
            vu.sfpmad(_ONE, _L0, _L1, _L0, MadMod1.NEGATE_VC)
        elif self.op == RoundingOp.FLOOR:
            vu.sfpgt(_L0, _L1, GtMod1.SET_CC)
            vu.sfpmad(_ONE, _L1, _NEG_ONE, _L1, MadMod1(0))
            vu.sfpencc(0, EnccMod1(0))
        else:
            vu.sfpgt(_L1, _L0, GtMod1.SET_CC)
            vu.sfpmad(_ONE, _L1, _ONE, _L1, MadMod1(0))
            vu.sfpencc(0, EnccMod1(0))


@dataclass(frozen=True)
class ReluMin(_FloatDestOp):
    """``_relu_min_`` on a float Dest: the threshold where it is larger than
    x, else x. A NaN is unordered, so it passes."""

    threshold: float = 5.0

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(self.threshold > x, self.threshold, x)

    def instructions(self, vu: VectorUnit) -> None:
        vu.sfploadi(_L2, self.threshold)
        vu.sfpgt(_L0, _L2, GtMod1.SET_CC)
        vu.sfpmov(_L2, _L0, MovMod1(0))
        vu.sfpencc(0, EnccMod1(0))


@dataclass(frozen=True)
class ReluMax(_FloatDestOp):
    """``_relu_max_`` on a float Dest: x capped at the threshold, then
    SFPNONLINEAR's ReLU, which zeroes a negative x and -0.0."""

    threshold: float = 5.0
    _result: ClassVar[int] = _L1

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return nonlinear_relu(torch.where(x > self.threshold, self.threshold, x))

    def instructions(self, vu: VectorUnit) -> None:
        vu.sfploadi(_L2, self.threshold)
        vu.sfpgt(_L2, _L0, GtMod1.SET_CC)
        vu.sfpmov(_L2, _L0, MovMod1(0))
        vu.sfpencc(0, EnccMod1(0))
        vu.sfpnonlinear(_L0, _L1, NonlinearMod1.RELU)


@dataclass(frozen=True)
class Lrelu(_FloatDestOp):
    """``_calculate_lrelu_``: x * slope + 0.0 where x has its sign bit set,
    else x, so -0.0 comes out +0.0. The slope is an fp32 bit pattern, 0.1 by
    default."""

    slope_bits: int = 0x3DCCCCCD

    def values(self, x: torch.Tensor) -> torch.Tensor:
        scaled = _mad(x, _fp32_bits(self.slope_bits), torch.zeros_like(x))
        return torch.where(torch.signbit(x), scaled, x)

    def instructions(self, vu: VectorUnit) -> None:
        vu.sfploadi(_L2, _fp32_bits(self.slope_bits))
        vu.sfpsetcc(0, _L0, SetccMod1.LREG_LT0)
        vu.sfpmad(_L0, _L2, _ZERO, _L0, MadMod1(0))
        vu.sfpencc(0, EnccMod1(0))


@dataclass(frozen=True)
class Dropout(_FloatDestOp):
    """``calculate_dropout`` at probability 0, where the kernel skips the
    random compare and keeps every datum: x * scale + 0.0, so -0.0 comes out
    +0.0. At any other probability it drops datums by its PRNG, which is not
    modelled. The kernel loads `scale` as an fp32 word, 2.0 by default."""

    scale: float = 2.0

    def _scale(self) -> float:
        return struct.unpack("<f", struct.pack("<f", self.scale))[0]

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return _mad(x, self._scale(), torch.zeros_like(x))

    def instructions(self, vu: VectorUnit) -> None:
        vu.sfploadi(_L1, self._scale())
        vu.sfpmad(_L0, _L1, _ZERO, _L0, MadMod1(0))


@dataclass(frozen=True)
class Clamp(_FloatDestOp):
    """``calculate_clamp``: `low` where x is below it, else `high` where x is
    at or above it, else x. A NaN is unordered, so it passes. The else-if
    needs the flag stack, which is not modelled, so Granular computes it on
    values."""

    low: float = -1.0
    high: float = 1.0

    def values(self, x: torch.Tensor) -> torch.Tensor:
        return torch.where(
            x < self.low, self.low, torch.where(x >= self.high, self.high, x)
        )

    def instructions(self, vu: VectorUnit) -> None:
        _write_values(vu, self)


class UnaryFunction(Enum):
    """The function a float unary kernel approximates."""

    RSQRT = auto()
    RECIPROCAL = auto()
    SQRT = auto()
    LOG = auto()
    LOG2 = auto()
    LOG10 = auto()
    ERFINV = auto()
    TANH = auto()
    SIGMOID = auto()
    SILU = auto()
    HARDMISH = auto()
    MISH = auto()
    TANHSHRINK = auto()
    SOFTPLUS = auto()
    SOFTSIGN = auto()
    I0 = auto()
    ERF = auto()
    ERFC = auto()
    DIGAMMA = auto()
    SIN = auto()
    COS = auto()
    TAN = auto()
    ACOSH = auto()
    ASINH = auto()
    ATANH = auto()
    ATAN = auto()
    ASIN = auto()
    ACOS = auto()
    GELU = auto()


def _i0(x: torch.Tensor) -> torch.Tensor:
    """I0, which is even and unbounded, so infinite at an infinity, where
    torch gives NaN."""
    return torch.where(torch.isinf(x), float("inf"), torch.special.i0(x))


def _hardmish(x: torch.Tensor) -> torch.Tensor:
    """x * clamp(0.5 * x + 1, 0, 1), each MAD rounded to fp32 as the kernel
    computes it."""
    scale = _mad(0.5, x, torch.ones_like(x)).clamp(0.0, 1.0)
    return _mad(x, scale)


def _gelu(x: torch.Tensor) -> torch.Tensor:
    """x * Phi(x), as 0.5 * x * erfc(-x / sqrt(2)), which does not cancel to
    zero in the negative tail."""
    return 0.5 * x * torch.special.erfc(-x / 2.0**0.5)


#: Each function on float64, and whether the kernel rounds its result to the
#: nearest bf16 for a Float16_b Dest, where the others leave the truncating
#: store to drop the low bits.
_FUNCTIONS: Dict[UnaryFunction, Tuple[Callable[[torch.Tensor], torch.Tensor], bool]] = {
    UnaryFunction.RSQRT: (torch.rsqrt, True),
    UnaryFunction.RECIPROCAL: (torch.reciprocal, False),
    UnaryFunction.SQRT: (torch.sqrt, False),
    UnaryFunction.LOG: (torch.log, True),
    UnaryFunction.LOG2: (torch.log2, True),
    UnaryFunction.LOG10: (torch.log10, True),
    UnaryFunction.ERFINV: (torch.erfinv, False),
    UnaryFunction.TANH: (torch.tanh, True),
    UnaryFunction.SIGMOID: (torch.sigmoid, False),
    UnaryFunction.SILU: (torch.nn.functional.silu, False),
    UnaryFunction.HARDMISH: (_hardmish, True),
    UnaryFunction.MISH: (torch.nn.functional.mish, True),
    UnaryFunction.TANHSHRINK: (lambda x: x - torch.tanh(x), True),
    UnaryFunction.SOFTPLUS: (torch.nn.functional.softplus, True),
    UnaryFunction.SOFTSIGN: (torch.nn.functional.softsign, False),
    UnaryFunction.I0: (_i0, False),
    UnaryFunction.ERF: (torch.erf, True),
    UnaryFunction.ERFC: (torch.erfc, False),
    UnaryFunction.DIGAMMA: (torch.digamma, False),
    UnaryFunction.SIN: (torch.sin, True),
    UnaryFunction.COS: (torch.cos, True),
    UnaryFunction.TAN: (torch.tan, True),
    UnaryFunction.ACOSH: (torch.acosh, True),
    UnaryFunction.ASINH: (torch.asinh, True),
    UnaryFunction.ATANH: (torch.atanh, True),
    UnaryFunction.ATAN: (torch.atan, True),
    UnaryFunction.ASIN: (torch.asin, True),
    UnaryFunction.ACOS: (torch.acos, True),
    UnaryFunction.GELU: (_gelu, True),
}


@dataclass(frozen=True)
class MathFunction(_FloatDestOp):
    """A float unary kernel as the function it approximates: computed on the
    loaded value in float64 and rounded once to fp32.

    The kernels' polynomials and tables are not modelled, as for
    SFPNONLINEAR's exponential, so a result is the correctly rounded fp32 of
    the function rather than the kernel's approximation of it. For a
    Float16_b Dest, the kernels that round to the nearest bf16 before the
    store do so here too, and the others leave the store to truncate.
    Granular writes the same value into the loaded register.
    """

    function: UnaryFunction

    def values(self, x: torch.Tensor) -> torch.Tensor:
        fn, _ = _FUNCTIONS[self.function]
        return flush_to_zero(_to_fp32(fn(x.to(torch.float64))))

    def _rounded(self, x: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
        """The result as the kernel hands it to the store."""
        if self.function == UnaryFunction.GELU and dest_format == DataFormat.Float16_b:
            # On a 16-bit Dest the kernel's contract is torch's bf16 gelu,
            # which saturates to 0 below about -5.5.
            return torch.nn.functional.gelu(x.to(torch.bfloat16)).to(torch.float64)
        value = self.values(x)
        if dest_format == DataFormat.Float16_b and _FUNCTIONS[self.function][1]:
            value = _to_bf16(value, nearest=True)
        return value

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The function of one Dest tile holding `dest_format`, as the new
        Dest."""
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(
                f"{self.function.name} on a {dest_format} Dest is not modelled"
            )
        if model == SfpuModel.Simplified:
            x = dest_values.to(torch.float64)
            return _simplified_store(self._rounded(x, dest_format), dest_format)
        name = self.function.name.lower()
        dst, vu, addr = _start(blocks, dest_values, dest_format, geometry, name)
        vu.sfpload(_L0, Mod0.SRCB, addr)
        value = self._rounded(vu.lreg[_L0], dest_format)
        vu._write(_L0, value, vu.lane_enabled())  # pylint: disable=protected-access
        vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())


class Extremum(Enum):
    """Which of two values a max/min keeps."""

    MAX = auto()
    MIN = auto()


def _total_order_key(values: torch.Tensor) -> torch.Tensor:
    """Each fp32 value's rank in the order the SFPU compares floats in: by the
    bits as sign and magnitude, so -NaN < -Inf < ... < -0 < +0 < ... < +Inf
    < +NaN."""
    bits = _to_fp32(values).to(torch.float32).contiguous().view(torch.int32)
    bits = bits.to(torch.int64)
    return torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


@dataclass(frozen=True)
class UnaryMaxMin:
    """``calculate_unary_max_min``: the larger or smaller of x and `scalar`,
    in place on one Dest tile.

    On a float Dest the scalar is an fp32 and the compare is SFPSWAP's, in
    the total order of the bits, so -0.0 is below +0.0 and +NaN above
    everything. That order is on the bits of the word, which the values
    model leaves out, so Granular computes it on the loaded register. On an
    Int32 Dest it is an integer compare.
    """

    extremum: Extremum
    scalar: float

    @property
    def runs_on_sfpu(self) -> bool:
        """Always."""
        return True

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """The format Dest held, which the store keeps."""
        return dest_format

    def _select(self, x: torch.Tensor) -> torch.Tensor:
        """The kept value of each lane of fp32 values."""
        s = torch.full_like(x, float(_fp32(self.scalar)))
        x_key, s_key = _total_order_key(x), _total_order_key(s)
        keep_x = x_key >= s_key if self.extremum == Extremum.MAX else x_key <= s_key
        return torch.where(keep_x, x, s)

    def apply(
        self,
        blocks: "DataTransferBlocks",
        dest_values: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """The max or min of one Dest tile holding `dest_format` and the
        scalar, as the new Dest."""
        if dest_format == DataFormat.Int32:
            x = dest_values.to(torch.int64)
            s = torch.full_like(x, int(self.scalar))
            pick = torch.maximum if self.extremum == Extremum.MAX else torch.minimum
            return pick(x, s).to(torch.int32)
        if dest_format not in _FLOAT_FORMATS:
            raise ValueError(f"a unary max/min on a {dest_format} Dest is not modelled")
        if model == SfpuModel.Simplified:
            x = dest_values.to(torch.float64)
            return _simplified_store(flush_to_zero(self._select(x)), dest_format)
        dst, vu, addr = _start(
            blocks, dest_values, dest_format, geometry, "unary_max_min"
        )
        vu.sfpload(_L0, Mod0.SRCB, addr)
        value = self._select(vu.lreg[_L0])
        vu._write(_L0, value, vu.lane_enabled())  # pylint: disable=protected-access
        vu.sfpstore(_L0, Mod0.SRCB, addr)
        return dst.read_values(dest_format, dest_values.numel())


__all__ = [
    "Abs",
    "Clamp",
    "Dropout",
    "Exp",
    "Extremum",
    "Lrelu",
    "MathFunction",
    "Negative",
    "ReluMax",
    "ReluMin",
    "Rounding",
    "RoundingOp",
    "Signbit",
    "UnaryFunction",
    "UnaryMaxMin",
    "ZeroComp",
    "ZeroCompare",
    "exp_fp32_accurate",
]

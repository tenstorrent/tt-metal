# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""Binary SFPU: an op that reads two Dest tiles and writes a third, as
``call_binary_sfpu_operation_quasar`` runs it.

The ops a few instructions long (add, sub, rsub and mul of floats, add and
rsub of Int32, copy_dest, bitwise, shifts, mask and add_top_row) are
transcribed for the Vector Unit, which ``SfpuModel.Granular`` drives one
instruction at a time. The rest are long instruction sequences (div, pow,
atan2, the integer divisions, gcd, quant) or select by the order of the raw
32-bit word (max, min and the Int32 comparisons), so they are modelled on the
values in Dest in both modes, the way ``SfpuModel.Simplified`` runs every op.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Sequence

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import (
    BroadcastType,
    DstRoundingMode,
    MathOperation,
    VectorMode,
)
from helpers.tile_constants import MAX_FACE_R_DIM

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    CastMod1,
    EnccMod1,
    IaddMod1,
    MadMod1,
    Mod0,
    MovMod1,
    RoundingMode,
    SetccMod1,
    ShftMod1,
    StochRndMod1,
    VectorUnit,
)
from ..golden import SfpuModel
from .sfpu import (
    _DEST_TILE_ROWS,
    _FLOAT_FORMATS,
    _L0,
    _L1,
    _L2,
    _L3,
    _MEMORY_MODE,
    _ONE,
    _VECTOR_MODE_FACES,
    _ZERO,
    _check_dest_tile,
    _config_reset,
    _flush,
    _read_dest_tile,
    _simplified_store,
    _start_dest_tiles,
    harness_boot,
)

if TYPE_CHECKING:
    from ...data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

_M = MathOperation
_FACE_SIZE = MAX_FACE_R_DIM * MAX_FACE_R_DIM
_INT32_MAX = 2**31 - 1
_INT8_RANGE = (-128, 127)
_UINT8_RANGE = (0, 255)
# The int8 input's offset-128 bias, which the int8-input quant kernels undo
# with an XOR.
_INT8_BIAS = 0x80
# torch.isclose's defaults, which the ISCLOSE dispatch hard-codes.
_ISCLOSE_RTOL = 1e-5
_ISCLOSE_ATOL = 1e-8
# The Dest rows add_top_row walks in a tile: rows 0 to 3 of faces 0 and 1,
# on the even and then the odd columns.
_TOP_ROW_ADDRESSES = torch.tensor([0, 2, 16, 18])

_FLOAT_ARITHMETIC = frozenset(
    {_M.SfpuElwadd, _M.SfpuElwsub, _M.SfpuElwrsub, _M.SfpuElwmul}
)
_SHIFTS = frozenset(
    {_M.SfpuElwLeftShift, _M.SfpuElwRightShift, _M.SfpuElwLogicalRightShift}
)
_BITWISE = {
    _M.SfpuBitwiseAnd: VectorUnit.sfpand,
    _M.SfpuBitwiseOr: VectorUnit.sfpor,
    _M.SfpuBitwiseXor: VectorUnit.sfpxor,
}
_MASKS = {_M.SfpuMask: 0.0, _M.SfpuMaskPosinf: float("inf")}
_MAX_MIN = frozenset(
    {_M.SfpuBinaryMax, _M.SfpuBinaryMin, _M.SfpuMaxInt32, _M.SfpuMinInt32}
)
_INT_COMPARISONS = {
    _M.SfpuElwGt: torch.gt,
    _M.SfpuElwLt: torch.lt,
    _M.SfpuElwLe: torch.le,
    _M.SfpuElwGe: torch.ge,
}
# The compound float ops, each rounded to Float16_b to nearest even before
# the store into a 16-bit Dest, as their kernels do.
_ROUNDED_FLOAT_OPS: Dict[MathOperation, Callable] = {
    _M.SfpuAtan2: torch.atan2,
    _M.SfpuElwpow: torch.pow,
    _M.SfpuLogaddexp: torch.logaddexp,
    _M.SfpuLogaddexp2: torch.logaddexp2,
    _M.SfpuBinaryRemainder: torch.remainder,
    _M.SfpuBinaryFmod: torch.fmod,
}


def _multigammaln_p4(x: torch.Tensor) -> torch.Tensor:
    """torch.mvlgamma(x, p=4) spelled out, which raises for x <= 1.5."""
    terms = sum(torch.special.gammaln(x - i / 2) for i in range(4))
    return terms + 3.0 * math.log(math.pi)


# The fused BF16 backward kernels, by the forward function f of each, at the
# parameters TT-NN fits them to. Each computes grad * f'(x) for x in tile src0
# and grad in tile src1.
_BACKWARD: Dict[MathOperation, Callable] = {
    _M.SfpuAbsBw: torch.abs,
    _M.SfpuAcosBw: torch.acos,
    _M.SfpuAsinBw: torch.asin,
    _M.SfpuAsinhBw: torch.asinh,
    _M.SfpuAtanhBw: torch.atanh,
    _M.SfpuCoshBw: torch.cosh,
    _M.SfpuEluBw: lambda x: torch.nn.functional.elu(x, alpha=1.0),
    _M.SfpuErfBw: torch.erf,
    _M.SfpuErfinvBw: torch.erfinv,
    _M.SfpuExp2Bw: torch.exp2,
    _M.SfpuExpm1Bw: torch.expm1,
    _M.SfpuHardshrinkBw: lambda x: torch.nn.functional.hardshrink(x, 0.5),
    _M.SfpuHardsigmoidBw: torch.nn.functional.hardsigmoid,
    _M.SfpuHardswishBw: torch.nn.functional.hardswish,
    _M.SfpuHardtanhBw: lambda x: torch.nn.functional.hardtanh(x, -1.0, 1.0),
    _M.SfpuLeakyReluBw: lambda x: torch.nn.functional.leaky_relu(x, 0.01),
    _M.SfpuLogBw: torch.log,
    _M.SfpuLog10Bw: torch.log10,
    _M.SfpuLog1pBw: torch.log1p,
    _M.SfpuLog2Bw: torch.log2,
    _M.SfpuLogSigmoidBw: torch.nn.functional.logsigmoid,
    _M.SfpuLogitBw: torch.logit,
    _M.SfpuMultigammalnBw: _multigammaln_p4,
    _M.SfpuReciprocalBw: torch.reciprocal,
    _M.SfpuReluBw: torch.relu,
    _M.SfpuRelu6Bw: torch.nn.functional.relu6,
    _M.SfpuRsqrtBw: torch.rsqrt,
    _M.SfpuSeluBw: torch.nn.functional.selu,
    _M.SfpuSigmoidBw: torch.sigmoid,
    _M.SfpuSiluBw: torch.nn.functional.silu,
    _M.SfpuSinhBw: torch.sinh,
    _M.SfpuSoftplusBw: lambda x: torch.nn.functional.softplus(
        x, beta=1.0, threshold=20.0
    ),
    _M.SfpuSoftshrinkBw: lambda x: torch.nn.functional.softshrink(x, 0.5),
    _M.SfpuSqrtBw: torch.sqrt,
    _M.SfpuSquareBw: torch.square,
    _M.SfpuTanhBw: torch.tanh,
}
# The quantization entry points, by how they read operand A and what they
# leave in Dest.
_QUANT_FP32_IN = frozenset({_M.SfpuQuant, _M.SfpuQuantUint8, _M.SfpuQuantInt8})
_QUANT_INT8_IN = frozenset(
    {
        _M.SfpuRequantInt8In,
        _M.SfpuRequantInt8InUint8Out,
        _M.SfpuRequantInt8InInt8Out,
        _M.SfpuDequantInt8,
    }
)
_QUANT_FP32_OUT = frozenset({_M.SfpuDequant, _M.SfpuDequantInt8})
_QUANT_UINT8_OUT = frozenset(
    {_M.SfpuQuantUint8, _M.SfpuRequantUint8, _M.SfpuRequantInt8InUint8Out}
)
_QUANT_INT8_OUT = frozenset(
    {_M.SfpuQuantInt8, _M.SfpuRequantInt8, _M.SfpuRequantInt8InInt8Out}
)
_QUANT = (
    _QUANT_FP32_IN
    | _QUANT_INT8_IN
    | _QUANT_FP32_OUT
    | _QUANT_UINT8_OUT
    | _QUANT_INT8_OUT
    | {_M.SfpuRequant}
)
# The ops whose kernel reads Int32 Dest words as sign-magnitude when
# SIGN_MAGNITUDE_FORMAT is set. All but the quant ops cast the words to two's
# complement, run the Int32 op and cast the result back.
_SIGN_MAGNITUDE_OPS = (
    frozenset(
        {
            _M.SfpuElwadd,
            _M.SfpuMulInt32,
            _M.SfpuMulSmShift23,
            _M.SfpuDivInt32,
            _M.SfpuDivInt32Floor,
            _M.SfpuRemainderInt32,
            _M.SfpuFmodInt32,
        }
    )
    | frozenset(_BITWISE)
    | frozenset(_INT_COMPARISONS)
    | _QUANT
)

_FLOAT_OPS = (
    _FLOAT_ARITHMETIC
    | frozenset(_ROUNDED_FLOAT_OPS)
    | frozenset(_BACKWARD)
    | frozenset(_MASKS)
    | {
        _M.SfpuElwdiv,
        _M.SfpuIsclose,
        _M.SfpuLogsigmoid,
        _M.SfpuNextafter,
        _M.SfpuCopyDest,
        _M.SfpuBinaryMax,
        _M.SfpuBinaryMin,
        _M.SfpuAddTopRow,
    }
)
_INT32_OPS = (
    _SHIFTS
    | frozenset(_BITWISE)
    | frozenset(_INT_COMPARISONS)
    | {
        _M.SfpuElwadd,
        _M.SfpuRsubInt32,
        _M.SfpuMulInt32,
        _M.SfpuMulSmShift23,
        _M.SfpuCopyDest,
        _M.SfpuGcd,
        _M.SfpuLcm,
        _M.SfpuDivInt32,
        _M.SfpuDivInt32Floor,
        _M.SfpuRemainderInt32,
        _M.SfpuFmodInt32,
        _M.SfpuMaxInt32,
        _M.SfpuMinInt32,
        _M.SfpuAddTopRow,
    }
)
_BCAST_OPS = frozenset({_M.SfpuElwadd, _M.SfpuElwsub, _M.SfpuElwmul})
# The ops modelled in VectorMode.RC only: the quant entry points, the masks and
# add_top_row pick the lanes they write themselves.
_RC_ONLY = _QUANT | frozenset(_MASKS) | {_M.SfpuAddTopRow}


def _word(values: torch.Tensor) -> torch.Tensor:
    """The 32-bit two's complement word of an integer, as an int64."""
    return values.to(torch.int64) & 0xFFFFFFFF


def _signed(word: torch.Tensor) -> torch.Tensor:
    """A 32-bit word read as a two's complement integer, as an int64."""
    return torch.where(word >= 2**31, word - 2**32, word)


def _sign_magnitude_word(ints: torch.Tensor) -> torch.Tensor:
    """The sign-magnitude word of an integer, -2**31 saturated, as the
    kernels' cast to sign-magnitude leaves it. A zero is +0."""
    magnitude = ints.abs().clamp(max=_INT32_MAX)
    return torch.where(ints < 0, magnitude | 2**31, magnitude)


def _from_sign_magnitude(word: torch.Tensor) -> torch.Tensor:
    """The integer a sign-magnitude word holds."""
    magnitude = word & _INT32_MAX
    return torch.where(word >= 2**31, -magnitude, magnitude)


def _fp32_of_words(word: torch.Tensor) -> torch.Tensor:
    """The fp32 a 32-bit word holds, as SFPLOAD in mode FP32 reads it."""
    return _signed(word).to(torch.int32).view(torch.float32)


def _round_half_even(values: torch.Tensor) -> torch.Tensor:
    """The nearest integer, ties to even, with a NaN taken to 0 as
    SFP_STOCH_RND takes it."""
    return torch.nan_to_num(torch.round(values), nan=0.0)


def _store_float(
    values: torch.Tensor, dest_format: DataFormat, round_nearest: bool
) -> torch.Tensor:
    """An fp32 result as a Dest of `dest_format` keeps it. A 16-bit Dest
    truncates it, unless the kernel rounded it to Float16_b to nearest even
    first."""
    values = _flush(values.to(torch.float32).to(torch.float64))
    if round_nearest and dest_format == DataFormat.Float16_b:
        values = values.to(torch.float32).to(torch.bfloat16).to(torch.float64)
    return _simplified_store(values, dest_format)


def _backward(function: Callable, x: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """grad * f'(x), by autograd in float64, as an fp32."""
    x = x.to(torch.float64).detach().requires_grad_()
    with torch.enable_grad():
        function(x).backward(grad.to(torch.float64))
    return x.grad.to(torch.float32)


def _broadcast(tile: torch.Tensor, bcast: BroadcastType) -> torch.Tensor:
    """A Dest tile with column 0 copied across every row, or row 0 down
    every column, as the bcast kernels read the bcast operand."""
    faces = tile.reshape(2, 2, MAX_FACE_R_DIM, MAX_FACE_R_DIM)
    if bcast == BroadcastType.Column:
        column = faces[:, 0, :, 0]
        faces = column[:, None, :, None].expand_as(faces)
    else:
        row = faces[0, :, 0, :]
        faces = row[None, :, None, :].expand_as(faces)
    return faces.reshape(tile.shape)


def _total_order_key(values: torch.Tensor) -> torch.Tensor:
    """A key that orders fp32 values as max and min do: -NaN below -inf and
    +NaN above +inf, and -0 below +0."""
    bits = values.to(torch.float32).view(torch.int32).to(torch.int64)
    return torch.where(bits < 0, -(bits & _INT32_MAX) - 1, bits)


@dataclass(frozen=True)
class BinarySfpu:
    """``call_binary_sfpu_operation_quasar``: `mathop` from Dest tiles `src0`
    and `src1` into tile `dst`.

    Operand k of a run sits in Dest tile k, for every tile up to the
    largest index, and the result goes to tile `dst`, which keeps what it
    held outside the faces or rows the op writes. `vector_mode` picks the
    faces the op walks, for every op but the quant entry points, the masks
    and add_top_row, and without a bcast. A tile smaller than 32x32 runs in
    VectorMode.None_, which walks face 0, and has to fit in it. `bcast` reads
    tile `src1` with its column 0 or row 0 broadcast, for add, sub and mul.
    `rounding` NearestEven rounds a float add, sub or rsub into a 16-bit Dest
    instead of truncating it.

    `sign_magnitude` is the kernel's SIGN_MAGNITUDE_FORMAT. With a
    ``twos_complement`` run, which stages each Int32 word as it is, the op
    reads its operands' words as sign-magnitude and writes its result back
    as one. `zero_point` is the quant kernels' runtime fp32 zero point,
    which they add to the input of the round, or after it for quant.
    """

    mathop: MathOperation
    src0: int = 0
    src1: int = 1
    dst: int = 0
    vector_mode: VectorMode = VectorMode.RC
    bcast: BroadcastType = BroadcastType.None_
    rounding: DstRoundingMode = DstRoundingMode.Default
    sign_magnitude: bool = False
    zero_point: float = 0.0

    def __post_init__(self) -> None:
        op = self.mathop
        if op not in _FLOAT_OPS | _INT32_OPS | _QUANT:
            raise ValueError(f"binary SFPU {op.name} is not modelled")
        if min(self.src0, self.src1, self.dst) < 0:
            raise ValueError("a Dest tile index must not be negative")
        if self.vector_mode != VectorMode.RC and (
            self.vector_mode not in _VECTOR_MODE_FACES
            or op in _RC_ONLY
            or self.bcast != BroadcastType.None_
        ):
            raise ValueError(f"{op.name} in {self.vector_mode} is not modelled")
        if self.bcast != BroadcastType.None_ and (
            op not in _BCAST_OPS
            or self.bcast not in (BroadcastType.Column, BroadcastType.Row)
        ):
            raise ValueError(f"{op.name} with a {self.bcast} bcast is not modelled")
        if self.rounding != DstRoundingMode.Default and op not in (
            _M.SfpuElwadd,
            _M.SfpuElwsub,
            _M.SfpuElwrsub,
        ):
            raise ValueError(f"{op.name} rounds by its kernel, not by {self.rounding}")
        if self.sign_magnitude and op not in _SIGN_MAGNITUDE_OPS:
            raise ValueError(f"{op.name} has no sign-magnitude form")
        if op in _MASKS and (self.src1 != self.src0 + 1 or self.dst != self.src0):
            # The mask kernels hard-code the mask in the next tile, in place.
            raise ValueError(
                f"{op.name} reads its mask from tile src0 + 1 and writes tile "
                f"src0, got ({self.src0}, {self.src1}, {self.dst})"
            )

    @property
    def inputs(self) -> int:
        """The Dest tiles the kernel stages: every one up to the largest
        index."""
        return max(self.src0, self.src1, self.dst) + 1

    @property
    def out_tile(self) -> int:
        return self.dst

    def operand_dest_format(self, operand: int, dest_format: DataFormat) -> DataFormat:
        """The int8-input quant ops take operand A as the UInt8 byte the
        unpacker lands, and every other operand in `dest_format`."""
        if self.mathop in _QUANT_INT8_IN and operand == self.src0:
            return DataFormat.UInt8
        return dest_format

    def dest_format_after(self, dest_format: DataFormat) -> DataFormat:
        """Dequant leaves fp32 in Dest and the other quant ops integers.
        Every other op keeps the Dest format."""
        if self.mathop in _QUANT_FP32_OUT:
            return DataFormat.Float32
        if self.mathop in _QUANT:
            return DataFormat.Int32
        return dest_format

    def apply(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
        model: SfpuModel = SfpuModel.Granular,
    ) -> torch.Tensor:
        """Tile `dst`, once the op has run on Dest tiles holding `operands`
        in `dest_format`."""
        _check_dest_tile(
            geometry, _VECTOR_MODE_FACES[self.vector_mode], self.mathop.name
        )
        self._check_format(dest_format)
        operands = [self._read_ints(x, dest_format, geometry) for x in operands]
        if model == SfpuModel.Granular and self._is_transcribed(dest_format):
            result = self._granular(blocks, operands, dest_format, geometry)
        else:
            result = self._values(operands, dest_format, geometry)
        return self._write_ints(result, self.dest_format_after(dest_format), geometry)

    # ------------------------------------------------------------------
    # Int32 words
    # ------------------------------------------------------------------

    def _reads_raw_sign_magnitude(
        self, dest_format: DataFormat, geometry: Geometry
    ) -> bool:
        """Whether the kernel reads sign-magnitude words staged as two's
        complement ones. The quant ops read their raw words themselves."""
        return (
            self.sign_magnitude
            and geometry.twos_complement
            and dest_format == DataFormat.Int32
            and self.mathop not in _QUANT
        )

    def _read_ints(
        self, values: torch.Tensor, dest_format: DataFormat, geometry: Geometry
    ) -> torch.Tensor:
        """Dest values as the integers the kernel means by them."""
        if not self._reads_raw_sign_magnitude(dest_format, geometry):
            return values
        return _from_sign_magnitude(_word(values)).to(torch.int32)

    def _write_ints(
        self, values: torch.Tensor, dest_format: DataFormat, geometry: Geometry
    ) -> torch.Tensor:
        """The kernel's integers as the Dest values of their stored words."""
        if not self._reads_raw_sign_magnitude(dest_format, geometry):
            return values
        return _signed(_sign_magnitude_word(values.to(torch.int64))).to(torch.int32)

    # ------------------------------------------------------------------
    # The instruction model
    # ------------------------------------------------------------------

    def _check_format(self, dest_format: DataFormat) -> None:
        op = self.mathop
        if op in _QUANT:
            if dest_format not in (DataFormat.Int32, DataFormat.Float32):
                raise ValueError(f"{op.name} on a {dest_format} Dest is not modelled")
        elif dest_format == DataFormat.Int32:
            if op not in _INT32_OPS:
                raise ValueError(f"{op.name} on an Int32 Dest is not modelled")
        elif dest_format in _FLOAT_FORMATS:
            if op not in _FLOAT_OPS:
                raise ValueError(f"{op.name} on a float Dest is not modelled")
            if op == _M.SfpuAddTopRow and dest_format != DataFormat.Float32:
                raise ValueError("add_top_row is modelled on a 32-bit Dest only")
            if op == _M.SfpuNextafter and dest_format != DataFormat.Float32:
                raise ValueError("nextafter is modelled on a 32-bit Dest only")
            if op in _BACKWARD and dest_format != DataFormat.Float16_b:
                raise ValueError(
                    f"{op.name} is modelled on a Float16_b Dest only, as its kernel is BF16"
                )
        else:
            raise ValueError(f"binary SFPU on a {dest_format} Dest is not modelled")

    def _is_transcribed(self, dest_format: DataFormat) -> bool:
        """Whether the op's instructions are transcribed for `dest_format`."""
        op = self.mathop
        if self.bcast != BroadcastType.None_:
            return False
        if op in (_M.SfpuCopyDest, _M.SfpuAddTopRow):
            return True
        if dest_format == DataFormat.Int32:
            return (
                op in _SHIFTS
                or op in _BITWISE
                or op in (_M.SfpuElwadd, _M.SfpuRsubInt32)
            )
        return op in _FLOAT_ARITHMETIC or op in _MASKS

    def _granular(
        self,
        blocks: "DataTransferBlocks",
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
    ) -> torch.Tensor:
        name = self.mathop.name
        if self.mathop == _M.SfpuAddTopRow:
            dst = blocks.sfpu_dst()
            for tile, values in enumerate(operands):
                dst.write_values(values, dest_format, row=tile * _DEST_TILE_ROWS)
            vu = blocks.sfpu_vector_unit(dst, _TOP_ROW_ADDRESSES.numel())
            harness_boot(vu)

            def addr(tile: int) -> torch.Tensor:
                return tile * _DEST_TILE_ROWS + _TOP_ROW_ADDRESSES

        else:
            dst, vu, addr = _start_dest_tiles(
                blocks,
                operands,
                dest_format,
                geometry,
                name,
                _VECTOR_MODE_FACES[self.vector_mode],
            )
        _config_reset(vu)
        op = self.mathop
        if op in _MASKS:
            self._mask_body(vu, addr)
        elif dest_format == DataFormat.Int32:
            self._int_body(vu, addr)
        else:
            self._float_body(vu, addr, dest_format)
        return _read_dest_tile(dst, dest_format, self.dst, operands[self.dst].numel())

    def _float_body(
        self, vu: VectorUnit, addr: Callable, dest_format: DataFormat
    ) -> None:
        """calculate_sfpu_binary: one SFPADD or SFPMUL, rounded to Float16_b
        to nearest even under NearestEven into a 16-bit Dest. copy_dest is a
        load and a store, and add_top_row an SFPADD of its four rows."""
        op = self.mathop
        mode = Mod0.SRCB
        if op == _M.SfpuCopyDest:
            mode = _MEMORY_MODE[dest_format]
        vu.sfpload(_L0, mode, addr(self.src0))
        if op != _M.SfpuCopyDest:
            vu.sfpload(_L1, mode, addr(self.src1))
        if op in (_M.SfpuElwadd, _M.SfpuAddTopRow):
            vu.sfpadd(_ONE, _L0, _L1, _L0, MadMod1(0))
        elif op == _M.SfpuElwsub:
            vu.sfpadd(_ONE, _L0, _L1, _L0, MadMod1.NEGATE_VC)
        elif op == _M.SfpuElwrsub:
            vu.sfpadd(_ONE, _L1, _L0, _L0, MadMod1.NEGATE_VC)
        elif op == _M.SfpuElwmul:
            vu.sfpmul(_L0, _L1, _ZERO, _L0, MadMod1(0))
        if (
            self.rounding == DstRoundingMode.NearestEven
            and dest_format == DataFormat.Float16_b
        ):
            vu.sfpstochrnd(
                RoundingMode.NEAREST, 0, _ZERO, _L0, _L0, StochRndMod1.FP32_TO_FP16B
            )
        vu.sfpstore(_L0, mode, addr(self.dst))

    def _int_body(self, vu: VectorUnit, addr: Callable) -> None:
        """The Int32 ops on 32-bit words: SFPIADD for add and rsub, SFPAND,
        SFPOR or SFPXOR, with the casts of SIGN_MAGNITUDE_FORMAT around add
        and the bitwise ops, and SFPSHFT behind the kernels' guard that a
        shift amount outside [0, 31] gives 0."""
        op = self.mathop
        vu.sfpload(_L0, Mod0.INT32, addr(self.src0))
        if op != _M.SfpuCopyDest:
            vu.sfpload(_L1, Mod0.INT32, addr(self.src1))
        if op in (_M.SfpuElwadd, _M.SfpuAddTopRow) or op in _BITWISE:
            if self.sign_magnitude:
                vu.sfpcast(_L0, _L0, CastMod1.SM32_TO_INT32)
                vu.sfpcast(_L1, _L1, CastMod1.SM32_TO_INT32)
            if op in _BITWISE:
                _BITWISE[op](vu, _L1, _L0)
            else:
                vu.sfpiadd(0, _L1, _L0, IaddMod1.CC_NONE)
            if self.sign_magnitude:
                vu.sfpcast(_L0, _L0, CastMod1.INT32_TO_SM32)
        elif op == _M.SfpuRsubInt32:
            vu.sfpiadd(0, _L1, _L0, IaddMod1.ARG_2SCOMP_LREG_DST | IaddMod1.CC_NONE)
        elif op in _SHIFTS:
            self._shift_body(vu)
        vu.sfpstore(_L0, Mod0.INT32, addr(self.dst))

    def _shift_body(self, vu: VectorUnit) -> None:
        """LReg[0] shifted by LReg[1]: left, then 0 where the amount is out
        of range, or 0 where it is out of range, then right by its negation."""
        # LReg[2] = amount & ~31, which is nonzero outside [0, 31].
        vu.sfploadi(_L2, ~31)
        vu.sfpand(_L1, _L2)
        if self.mathop == _M.SfpuElwLeftShift:
            vu.sfpshft(0, _L1, _L0, ShftMod1(0))
        vu.sfpsetcc(0, _L2, SetccMod1.LREG_NE0)
        vu.sfploadi(_L0, 0)
        vu.sfpencc(0, EnccMod1(0))
        if self.mathop == _M.SfpuElwLeftShift:
            return
        vu.sfpmov(_L1, _L3, MovMod1(0))
        vu.sfpiadd(0, _ZERO, _L3, IaddMod1.ARG_2SCOMP_LREG_DST | IaddMod1.CC_NONE)
        arithmetic = self.mathop == _M.SfpuElwRightShift
        vu.sfpshft(0, _L3, _L0, ShftMod1.ARITHMETIC if arithmetic else ShftMod1(0))

    def _mask_body(self, vu: VectorUnit, addr: Callable) -> None:
        """calculate_mask: where the mask in the next tile is a zero of
        either sign, store 0.0, or +inf for mask_posinf, over the data."""
        vu.sfpload(_L0, Mod0.SRCB, addr(self.src1))
        vu.sfploadi(_L1, _MASKS[self.mathop])
        vu.sfpsetcc(0x800, _L0, SetccMod1.LREG_EQ0)
        vu.sfpstore(_L1, Mod0.SRCB, addr(self.dst))
        vu.sfpencc(0, EnccMod1(0))

    # ------------------------------------------------------------------
    # The value model
    # ------------------------------------------------------------------

    def _values(
        self,
        operands: Sequence[torch.Tensor],
        dest_format: DataFormat,
        geometry: Geometry,
    ) -> torch.Tensor:
        """The op on the Dest values in torch, merged into what tile `dst`
        held outside the lanes it writes."""
        a, b = operands[self.src0], operands[self.src1]
        if self.bcast != BroadcastType.None_:
            b = _broadcast(b, self.bcast)
        if self.mathop in _QUANT:
            return self._quant(a, b, dest_format, geometry)
        if dest_format == DataFormat.Int32:
            result = self._int_values(a.to(torch.int64), b.to(torch.int64))
        else:
            result = self._float_values(a, b, dest_format)
        held = operands[self.dst]
        written = self._written_lanes(a, b)
        return torch.where(written, result, held.to(result.dtype))

    def _written_lanes(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The lanes of tile `dst` the op stores."""
        lane = torch.arange(a.numel())
        if self.mathop == _M.SfpuAddTopRow:
            face, row = lane // _FACE_SIZE, (lane % _FACE_SIZE) // MAX_FACE_R_DIM
            return (face < 2) & (row < 4)
        if self.mathop in _MASKS:
            return b.to(torch.float64) == 0
        faces = torch.tensor(_VECTOR_MODE_FACES[self.vector_mode])
        return torch.isin(lane // _FACE_SIZE, faces)

    def _float_values(
        self, a: torch.Tensor, b: torch.Tensor, dest_format: DataFormat
    ) -> torch.Tensor:
        op = self.mathop
        x, y = (_flush(v.to(torch.float64)).to(torch.float32) for v in (a, b))
        if op in _MAX_MIN:
            larger = _total_order_key(x) >= _total_order_key(y)
            pick_a = larger if op == _M.SfpuBinaryMax else ~larger
            return _simplified_store(
                torch.where(pick_a, a, b).to(torch.float64), dest_format
            )
        if op == _M.SfpuCopyDest:
            return _simplified_store(a.to(torch.float64), dest_format)
        if op in _MASKS:
            return _store_float(torch.full_like(x, _MASKS[op]), dest_format, False)
        if op == _M.SfpuIsclose:
            close = torch.isclose(x, y, rtol=_ISCLOSE_RTOL, atol=_ISCLOSE_ATOL)
            return _store_float(close.to(torch.float32), dest_format, False)
        if op == _M.SfpuNextafter:
            # One fp32 step of a toward b, from the words as Dest holds them, so
            # a subnormal operand is stepped too. A subnormal result is stored
            # as a zero of its sign.
            step = torch.nextafter(a.to(torch.float32), b.to(torch.float32))
            return _store_float(step, dest_format, False)
        if op == _M.SfpuLogsigmoid:
            # x, with exp(-x) in the other tile, which only the kernel needs.
            return _store_float(torch.nn.functional.logsigmoid(x), dest_format, False)
        if op == _M.SfpuElwdiv:
            # x / 0 is an infinity of the sign of x, whatever the zero's sign.
            quotient = torch.where(
                y == 0,
                torch.where(
                    x == 0,
                    float("nan"),
                    torch.copysign(torch.full_like(x, float("inf")), x),
                ),
                x / y,
            )
            return _store_float(quotient, dest_format, True)
        if op in _ROUNDED_FLOAT_OPS:
            return _store_float(_ROUNDED_FLOAT_OPS[op](x, y), dest_format, True)
        if op in _BACKWARD:
            # The kernel rounds the fp32 product to Float16_b once.
            return _store_float(_backward(_BACKWARD[op], x, y), dest_format, True)
        if op == _M.SfpuElwadd or op == _M.SfpuAddTopRow:
            result = x + y
        elif op == _M.SfpuElwsub:
            result = x - y
        elif op == _M.SfpuElwrsub:
            result = y - x
        else:
            # SFPMUL adds a +0.0, so a -0.0 product comes out +0.0.
            result = x * y + 0.0
        nearest = self.rounding == DstRoundingMode.NearestEven
        return _store_float(result, dest_format, nearest)

    def _int_values(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The Int32 ops on int64 values, each result wrapped to 32 bits as
        the kernel's two's complement arithmetic wraps it."""
        op = self.mathop
        if op in (_M.SfpuElwadd, _M.SfpuAddTopRow):
            result = a + b
        elif op == _M.SfpuRsubInt32:
            result = b - a
        elif op == _M.SfpuMulInt32:
            result = a * b
        elif op == _M.SfpuMulSmShift23:
            magnitude = (a.abs() * b.abs()) >> 23
            result = torch.where((a < 0) != (b < 0), -magnitude, magnitude)
        elif op == _M.SfpuCopyDest:
            result = a
        elif op in _INT_COMPARISONS:
            result = _INT_COMPARISONS[op](a, b).to(torch.int64)
        elif op == _M.SfpuMaxInt32:
            result = torch.maximum(a, b)
        elif op == _M.SfpuMinInt32:
            result = torch.minimum(a, b)
        elif op == _M.SfpuGcd:
            result = torch.gcd(a, b)
        elif op == _M.SfpuLcm:
            result = torch.lcm(a, b).abs()
        elif op == _M.SfpuDivInt32:
            result = torch.div(a, b, rounding_mode="trunc")
        elif op == _M.SfpuDivInt32Floor:
            result = torch.div(a, b, rounding_mode="floor")
        elif op == _M.SfpuRemainderInt32:
            # A zero divisor leaves the dividend: the kernel's quotient is 0.
            result = torch.where(
                b == 0, a, torch.remainder(a, torch.where(b == 0, 1, b))
            )
        elif op == _M.SfpuFmodInt32:
            result = torch.where(b == 0, a, torch.fmod(a, torch.where(b == 0, 1, b)))
        elif op in _BITWISE:
            torch_op = {
                _M.SfpuBitwiseAnd: torch.bitwise_and,
                _M.SfpuBitwiseOr: torch.bitwise_or,
                _M.SfpuBitwiseXor: torch.bitwise_xor,
            }[op]
            result = torch_op(_word(a), _word(b))
        else:
            result = self._shift_values(a, b)
        result = _signed(_word(result))
        if self.sign_magnitude and op in (_M.SfpuElwadd, _M.SfpuMulInt32):
            # The cast back to sign-magnitude has no -2**31.
            result = result.clamp(min=-_INT32_MAX)
        return result.to(torch.int32)

    def _shift_values(self, a: torch.Tensor, amount: torch.Tensor) -> torch.Tensor:
        """A shift of the word of `a`, 0 where `amount` is outside [0, 31]."""
        in_range = (amount >= 0) & (amount <= 31)
        places = amount.clamp(0, 31)
        if self.mathop == _M.SfpuElwLeftShift:
            shifted = _word(a) << places
        elif self.mathop == _M.SfpuElwRightShift:
            shifted = a >> places
        else:
            shifted = _word(a) >> places
        return torch.where(in_range, shifted, 0)

    def _quant(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        dest_format: DataFormat,
        geometry: Geometry,
    ) -> torch.Tensor:
        """The quantization entry points, on the Dest words of operand A and
        the fp32 scale B.

        Quant rounds A * B and adds the zero point after. Requant rounds
        A * B + zero point, one SFPMAD. Both round to nearest even and
        saturate to the output range, an Int8 output keeping its two's
        complement byte. Dequant is (A + zero point) * B, an SFPADD and an
        SFPMUL.
        """
        op = self.mathop
        if op in _QUANT_INT8_IN:
            # The UInt8 unpacker's byte, unbiased by the kernel's XOR.
            a_value = (a.to(torch.int64) ^ _INT8_BIAS).to(torch.float32)
            scale = b.to(torch.float32)
        else:
            a_word, b_word = self._words(a, geometry), self._words(b, geometry)
            scale = _fp32_of_words(b_word)
            if op in _QUANT_FP32_IN:
                a_value = _fp32_of_words(a_word)
            else:
                ints = (
                    _from_sign_magnitude(a_word)
                    if self.sign_magnitude
                    else _signed(a_word)
                )
                a_value = ints.to(torch.float32)
        zero_point = torch.tensor(self.zero_point, dtype=torch.float32)
        if op in _QUANT_FP32_OUT:
            return ((a_value + zero_point) * scale).to(torch.float32)
        a64, scale64 = a_value.to(torch.float64), scale.to(torch.float64)
        if op in _QUANT_FP32_IN:
            rounded = _round_half_even(
                (a64 * scale64).to(torch.float32).to(torch.float64)
            )
            rounded = rounded + float(zero_point)
        else:
            fused = (a64 * scale64 + float(zero_point)).to(torch.float32)
            rounded = _round_half_even(fused.to(torch.float64))
        low, high = _UINT8_RANGE if op in _QUANT_UINT8_OUT else _INT8_RANGE
        q = rounded.clamp(low, high).to(torch.int64)
        if op in _QUANT_INT8_OUT:
            q = q & 0xFF
        elif self.sign_magnitude:
            q = _signed(_sign_magnitude_word(q))
        return q.to(torch.int32)

    @staticmethod
    def _words(values: torch.Tensor, geometry: Geometry) -> torch.Tensor:
        """The 32-bit words of Int32 Dest values, two's complement as a
        ``twos_complement`` run stages them, or else sign-magnitude."""
        if geometry.twos_complement:
            return _word(values)
        return _sign_magnitude_word(values.to(torch.int64))


__all__ = ["BinarySfpu"]

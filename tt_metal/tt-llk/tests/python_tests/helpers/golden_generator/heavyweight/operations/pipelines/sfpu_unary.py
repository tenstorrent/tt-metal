# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU unary ops on one tile, on Dest or from one SrcS slot to another, as
the ``ckernel_sfpu_*.h`` kernels of Quasar run them.

``Exp`` is ``ckernel_sfpu_exp.h``: SFPNONLINEAR's exponential, or with a
32-bit result and no APPROXIMATION_MODE the fp32 polynomial path.
``Negative`` is ``ckernel_sfpu_negative.h``: a sign flip, or 0 - x on Int32.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Sequence

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import ApproximationMode

from ...data_transfer_blocks.l1_support import Geometry
from ...data_transfer_blocks.units.sfpu import (
    IaddMod1,
    Mod0,
    MovMod1,
    NonlinearMod1,
    SfpuReg,
    VectorUnit,
    _mad,
    _to_fp32,
    _wrap_int32,
    flush_to_zero,
    nonlinear_exp,
)
from ..chain import SrcS
from ..golden import SfpuModel
from .sfpu import (
    _FLOAT_FORMATS,
    _L0,
    _MEMORY_MODE,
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


__all__ = ["Exp", "Negative", "exp_fp32_accurate"]

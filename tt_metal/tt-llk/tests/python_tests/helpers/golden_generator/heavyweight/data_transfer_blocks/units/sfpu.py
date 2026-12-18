# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The SFPU: Dest into its registers, the arithmetic it does there, and back.

An LREG holds 32 bits, fp32 or a sign-magnitude int32. It is modelled a whole
tile at a time, as a float32 tensor or as an int64 tensor of the signed value.
See `README.md`, "units/sfpu.py".
"""

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import format_dict

from ..storage import INT_FORMAT_RANGE, saturate_to_integer


class Sfpu:
    """What the SFPU does to Dest, one tile at a time."""

    @staticmethod
    def load(dest_values: torch.Tensor) -> torch.Tensor:
        """SFPLOAD in the mode that matches what Dest holds.

        A float widens to fp32 and an integer becomes its signed value, both
        exactly. Two's-complement Int32 and sign-magnitude Int16 or Int8 read
        the same value, which is all an LREG keeps.
        """
        if dest_values.is_floating_point():
            return dest_values.to(torch.float32)
        return dest_values.to(torch.int64)

    @staticmethod
    def store(lreg: torch.Tensor, dest_format: DataFormat) -> torch.Tensor:
        """SFPSTORE into a Dest that holds `dest_format`.

        An fp32 LREG stored as Float16_b keeps its top 16 bits, which
        truncates. An integer that does not fit `dest_format` is refused,
        since no store mode it could take has been measured.
        """
        if dest_format == DataFormat.Float32:
            return lreg.to(torch.float32)
        if dest_format == DataFormat.Float16_b:
            bits = lreg.to(torch.float32).contiguous().view(torch.int32)
            return (bits & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
        bounds = INT_FORMAT_RANGE.get(dest_format)
        if bounds is None or lreg.is_floating_point():
            raise ValueError(
                f"an SFPU store of {lreg.dtype} into a {dest_format} Dest is "
                f"not modelled"
            )
        low, high = bounds
        if bool(((lreg < low) | (lreg > high)).any()):
            raise ValueError(
                f"an SFPU store into a {dest_format} Dest of a value outside "
                f"[{low}, {high}] is not modelled. Narrow it first with round()."
            )
        return lreg.to(format_dict[dest_format])

    @staticmethod
    def cast_int_to_float(lreg: torch.Tensor) -> torch.Tensor:
        """SFPCAST, sign-magnitude int32 to fp32, rounding to nearest even."""
        return lreg.to(torch.float64).to(torch.float32)

    @staticmethod
    def round(lreg: torch.Tensor, target: DataFormat) -> torch.Tensor:
        """SFP_STOCH_RND with deterministic rounding: narrow to `target`.

        A float narrows to Float16_b, or to an integer format, rounding to
        nearest even. An integer narrows to an 8-bit one. An integer result
        saturates to the sign-magnitude range, so Int8 holds [-127, 127].
        """
        if lreg.is_floating_point() and target == DataFormat.Float16_b:
            return lreg.to(torch.bfloat16).to(torch.float32)
        if target not in INT_FORMAT_RANGE:
            raise ValueError(f"an SFPU round to {target} is not modelled")
        if lreg.is_floating_point():
            # torch.round takes a tie to the even integer.
            lreg = torch.round(lreg.to(torch.float64))
        elif target not in (DataFormat.Int8, DataFormat.UInt8):
            raise ValueError(
                f"the SFPU narrows an integer to an 8-bit format only, not to "
                f"{target}. A store narrows the rest."
            )
        return saturate_to_integer(lreg, torch.int64, target)

    @staticmethod
    def relu(lreg: torch.Tensor) -> torch.Tensor:
        """Negative lanes become zero, as an unsigned conversion needs first."""
        return torch.clamp(lreg, min=0)

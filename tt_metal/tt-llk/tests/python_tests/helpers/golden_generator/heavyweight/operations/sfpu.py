# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""SFPU ops, each a transcription of a kernel's sequence of SFPU instructions.

An op runs in place on one Dest tile, between the copy into Dest and the pack.
It composes the ``blocks.sfpu_*`` primitives and holds no arithmetic itself.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from helpers.format_config import DataFormat

from ..data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS

if TYPE_CHECKING:
    from ..data_transfer_blocks.data_transfer_blocks import DataTransferBlocks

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
    ) -> torch.Tensor:
        """The cast on one Dest tile holding `dest_format`, as the new Dest."""
        if not self.runs_on_sfpu:
            return dest_values
        src_float = self.src_format in _FLOAT_FORMATS
        if dest_values.is_floating_point() != src_float:
            raise ValueError(
                f"a typecast from {self.src_format} cannot load a Dest holding "
                f"{dest_format}"
            )
        lreg = blocks.sfpu_load(dest_values)
        dst_float = self.dst_format in _FLOAT_FORMATS
        if src_float and not dst_float:
            if self.dst_format in _UNSIGNED:
                lreg = blocks.sfpu_relu(lreg)
            # One conversion that rounds the whole float and saturates. Int32
            # takes two in the kernel, split at 32767.5, which together round
            # every fp32 to nearest even, so one round models both.
            lreg = blocks.sfpu_round(lreg, self.dst_format)
        elif not src_float and dst_float:
            lreg = blocks.sfpu_cast_int_to_float(lreg)
        elif not src_float:
            if self.dst_format in _UNSIGNED and self.src_format not in _UNSIGNED:
                lreg = blocks.sfpu_relu(lreg)
            if self.dst_format in _EIGHT_BIT:
                lreg = blocks.sfpu_round(lreg, self.dst_format)
        if self.dst_format == DataFormat.Float16_b:
            lreg = blocks.sfpu_round(lreg, DataFormat.Float16_b)
        return blocks.sfpu_store(lreg, self.dest_format_after(dest_format))


__all__ = ["Typecast"]

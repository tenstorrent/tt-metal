# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The packer: Dest -> L1.

Owns the ``Dest -> L1`` legality table, the edge-mask polarity, and the
effects applied on the way out. See `README.md`, "units/pack.py".
"""

import warnings
from typing import FrozenSet, Mapping, Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import PackerReluType, StochasticRounding, format_dict

from ..l1_support import Geometry, L1Buffer, L1Support, rows_to_tiles, tiles_to_rows
from ..storage import (
    DEST_32_BIT_FORMATS,
    INT_FORMAT_RANGE,
    L1_BLOCK_MAGNITUDE_BITS,
    pack_early_round,
    round_to_block_lattice,
    saturate_to_integer,
    to_dest_storage,
    truncate_mantissa,
    truncate_to_l1_lattice,
)
from .pack_effects import (
    STOCH_RND_EFFECTS,
    PackEdgeMask,
    apply_pack_effects,
    is_deterministic,
)
from .warn import (
    UnmodelledHardwareWarning,
    caller_stacklevel,
    warn_dest_ties_unmodelled,
)


class Pack:
    """What the packer does to Dest on the way to L1."""

    def __init__(
        self,
        l1: L1Support,
        *,
        to_l1_formats: Optional[Mapping[DataFormat, FrozenSet[DataFormat]]] = None,
        edge_mask_masked_when_set: bool = False,
        promotes_outlier_to_32_bit_dest: bool = True,
        gasket_converts_wide_dest: bool = True,
        saturates_integer_output: bool = False,
        truncating_outputs: FrozenSet[DataFormat] = frozenset(),
        truncating_from_16_bit_dest: FrozenSet[DataFormat] = frozenset(),
        block_float_via_bfp8: bool = False,
        early_conversion: Optional[Mapping[DataFormat, Tuple[int, bool]]] = None,
        dest_ties_away: Optional[bool] = None,
    ) -> None:
        # Legal ``Dest -> L1`` pairs.
        self.to_l1_formats = to_l1_formats or {}

        # Whether a set bit in an edge-mask register masks the datum.
        self.edge_mask_masked_when_set = edge_mask_masked_when_set

        # Whether the harness promotes an exponent-B input with a Float16
        # output to a 32-bit Dest.
        self.promotes_outlier_to_32_bit_dest = promotes_outlier_to_32_bit_dest

        # Whether the gasket converts a 32-bit Dest before the packer sees it,
        # so the packer reads the *output* format rather than Dest's.
        self.gasket_converts_wide_dest = gasket_converts_wide_dest

        # Whether an integer output saturates, with a signed value packed to
        # UInt8 keeping its magnitude. Off, the L1 codec's cast decides.
        self.saturates_integer_output = saturates_integer_output

        # Output formats this packer truncates toward zero.
        self.truncating_outputs = truncating_outputs

        # Truncated only out of a 16-bit Dest. From a 32-bit one the gasket has
        # already converted, leaving nothing to truncate.
        self.truncating_from_16_bit_dest = truncating_from_16_bit_dest

        # Whether Bfp4 and Bfp2 are made by converting to Bfp8 and dropping
        # bits, rather than converting straight to the output width.
        self.block_float_via_bfp8 = block_float_via_bfp8

        # What the early conversion keeps, by output format.
        self.early_conversion = early_conversion or {}

        # Must match the Fpu's setting. Two units on one architecture rounding
        # differently is worse than either of them rounding wrongly, since only
        # one of them ever gets checked.
        self.dest_ties_away = dest_ties_away

        self.l1 = l1

    def truncates_to(self, l1_format: DataFormat, dest_format: DataFormat) -> bool:
        """Whether this packer truncates converting `dest_format` to `l1_format`."""
        if l1_format in self.truncating_outputs:
            return True
        return (
            l1_format in self.truncating_from_16_bit_dest
            and dest_format not in DEST_32_BIT_FORMATS
        )

    def check_pack_pair(self, dest_format: DataFormat, l1_format: DataFormat) -> None:
        """Refuse a ``Dest -> L1`` pair this architecture's packer cannot do.

        Without this check, packing a Float16 Dest to Float32 would return
        believable bytes for a conversion the hardware does not do. See
        `README.md`, "What the packer will and will not convert".
        """
        if not self.to_l1_formats:
            return
        allowed = self.to_l1_formats.get(dest_format, frozenset())
        if l1_format not in allowed:
            raise ValueError(
                f"{self.l1.name} cannot pack a {dest_format} Dest to "
                f"{l1_format}. From {dest_format} the packer reaches "
                f"{sorted(str(f) for f in allowed) or 'nothing'}."
            )

    def pack_src_format(
        self, dest_format: DataFormat, l1_format: DataFormat
    ) -> DataFormat:
        """The format the packer reads out of Dest.

        Usually Dest's own format. With a 32-bit Dest behind a converting
        gasket it is the output format, and the ReLU threshold is then encoded
        in that format.
        """
        if self.gasket_converts_wide_dest and dest_format in DEST_32_BIT_FORMATS:
            return l1_format
        return dest_format

    def check_outlier_promotion(
        self, dest_format: DataFormat, l1_format: DataFormat
    ) -> None:
        """Reject a 16-bit Dest that the harness would have promoted to 32-bit.

        ``TestConfig`` turns ``dest_acc`` on for an exponent-B input with a
        Float16 output, so the device runs 32-bit Dest. Without this check, the
        difference would look like an arithmetic bug.
        """
        if (
            self.promotes_outlier_to_32_bit_dest
            and dest_format is DataFormat.Float16_b
            and l1_format is DataFormat.Float16
        ):
            raise ValueError(
                f"{self.l1.name} never runs a {dest_format} Dest packed "
                f"to {l1_format}: an 8-bit-exponent input with a Float16 output "
                f"is the outlier TestConfig promotes to dest_acc=Yes, so the "
                f"device uses a 32-bit Dest. Pass dest_acc=True and a Float32 "
                f"dest_format to match it."
            )

    def dest_to_l1(
        self,
        dest_values: torch.Tensor,
        l1_format: DataFormat,
        dest_format: DataFormat = DataFormat.Float32,
        *,
        relu_type: PackerReluType = PackerReluType.NoRelu,
        relu_threshold: float = 0.0,
        edge_mask: Optional[PackEdgeMask] = None,
        stoch_rnd: StochasticRounding = StochasticRounding.No,
        geometry: Geometry = Geometry(),
        l1_acc_onto: Optional[L1Buffer] = None,
    ) -> bytearray:
        """Pack Dest into L1, the T2 half that mirrors the unpacker.

        The stages are early conversion, ReLU, edge mask, then late conversion.
        `dest_format` cannot be inferred from `l1_format` because Dest follows
        the *unpacker's* output. Any `stoch_rnd` other than ``No`` warns.
        `l1_acc_onto` is what L1 already holds, which L1 accumulation adds
        the packed datums onto.
        """
        self.l1.check_dest_format(dest_format)
        self.check_pack_pair(dest_format, l1_format)
        if not is_deterministic(stoch_rnd):
            # Name the stage that is actually randomised. With Fpu, the packer
            # behaves normally and it is the Dest write that drifts.
            warnings.warn(
                f"{stoch_rnd} cannot be reproduced: "
                f"{STOCH_RND_EFFECTS[stoch_rnd]}, driven by a device-seeded "
                f"pseudo-random sequence. These bytes are the round-to-nearest "
                f"result, which hardware matches only in expectation: each datum "
                f"may land one ULP of {l1_format} either side. Compare with PCC, "
                f"not exactly.",
                UnmodelledHardwareWarning,
                stacklevel=caller_stacklevel(),
            )
        self.check_outlier_promotion(dest_format, l1_format)
        # Usually a no-op, since src_to_dest already wrote at Dest precision.
        # It is a safety net for a caller that skipped Dest, which is the one
        # path where the tie rule here is observable, so it gates like the FPU.
        warn_dest_ties_unmodelled(
            dest_values, dest_format, self.dest_ties_away, self.l1.name
        )
        # A two's complement word packs into its own format unchanged, -2**31
        # included, which the sign-magnitude range would saturate.
        raw_word = (
            geometry.twos_complement
            and l1_format.is_integer()
            and l1_format == dest_format
        )
        if raw_word:
            values = dest_values.to(format_dict[dest_format])
        else:
            values = to_dest_storage(dest_values, dest_format, self.dest_ties_away)
        pack_src = self.pack_src_format(dest_format, l1_format)
        # Don't test ``pack_src != dest_format`` here. That gives the same
        # answer today only because Float32 Dest to Float32 L1 has a no-op
        # entry.
        if self.gasket_converts_wide_dest and dest_format in DEST_32_BIT_FORMATS:
            early = self.early_conversion.get(l1_format)
            if early is not None:
                # This runs before ReLU, so a datum just above the threshold
                # that narrows down onto it gets flushed.
                early_bits, stage_rounds = early
                # A packer that truncates to this output also truncates here.
                # Rounding early would survive the late stage and change bytes.
                if stage_rounds and not self.truncates_to(l1_format, dest_format):
                    values = pack_early_round(values, early_bits)
                else:
                    values = truncate_mantissa(values, early_bits)
        values = apply_pack_effects(
            values,
            relu_type=relu_type,
            relu_threshold=relu_threshold,
            threshold_format=pack_src,
            edge_mask=edge_mask,
            edge_mask_masked_when_set=self.edge_mask_masked_when_set,
        )
        block_bits = L1_BLOCK_MAGNITUDE_BITS.get(l1_format)
        if self.block_float_via_bfp8 and block_bits is not None:
            values = round_to_block_lattice(values, block_bits)
        elif self.truncates_to(l1_format, dest_format):
            truncated = truncate_to_l1_lattice(values, l1_format)
            if truncated is None:
                warnings.warn(
                    f"{self.l1.name} truncates when packing to {l1_format}, "
                    f"but this golden has no lattice for it, so the rounding "
                    f"codec is used instead. Those bytes are unverified.",
                    UnmodelledHardwareWarning,
                    stacklevel=caller_stacklevel(),
                )
            else:
                values = truncated
        if (
            self.saturates_integer_output
            and l1_format in INT_FORMAT_RANGE
            and not raw_word
        ):
            if l1_format is DataFormat.UInt8 and not values.is_floating_point():
                # Packing a signed integer to UInt8 drops the sign and keeps
                # the magnitude, so -5 lands as 5, not 0.
                values = values.to(torch.int64).abs()
            # The packer saturates a narrowing integer, where the L1 codec's
            # cast would wrap: an Int32 Dest of 1000 lands as 255 in UInt8.
            values = saturate_to_integer(values, values.dtype, l1_format)
        # Last, since the effects above work on tile positions.
        packed = self.l1.write(tiles_to_rows(values, geometry), l1_format, geometry)
        if l1_acc_onto is None:
            return packed
        return self._accumulate_onto(packed, l1_acc_onto, l1_format, geometry)

    def _accumulate_onto(
        self,
        packed: bytearray,
        held: L1Buffer,
        l1_format: DataFormat,
        geometry: Geometry,
    ) -> bytearray:
        """L1 accumulation: each packed datum added to the one L1 holds.

        Both are already in the L1 format, the sum is exact, and it lands in
        L1 rounded to that format. An integer sum saturates.
        """
        new, old = (
            rows_to_tiles(self.l1.read(buffer, l1_format, geometry), geometry)
            for buffer in (packed, held)
        )
        if new.is_floating_point():
            total = old.to(torch.float64) + new.to(torch.float64)
        else:
            total = old.to(torch.int64) + new.to(torch.int64)
            total = saturate_to_integer(total, total.dtype, l1_format)
        return self.l1.write(tiles_to_rows(total, geometry), l1_format, geometry)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The packer: Dest -> L1.

Owns the ``Dest -> L1`` legality table, the edge-mask polarity, and the
pipeline of effects the packer applies on the way out.

See `README.md`, "units/pack.py".
"""

import warnings
from typing import FrozenSet, Mapping, Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import PackerReluType, StochasticRounding

from ..l1_support import Geometry, L1Support
from ..storage import (
    DEST_32_BIT_FORMATS,
    L1_BLOCK_MAGNITUDE_BITS,
    pack_early_round,
    round_to_block_lattice,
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
from .warn import UnmodelledHardwareWarning, caller_stacklevel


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

        # Output formats this packer truncates toward zero.
        self.truncating_outputs = truncating_outputs

        # Output formats truncated only out of a 16-bit Dest. From a 32-bit
        # one the gasket has already converted, so the packer has nothing left
        # to truncate and rounds instead.
        self.truncating_from_16_bit_dest = truncating_from_16_bit_dest

        # Whether Bfp4 and Bfp2 are made by converting to Bfp8 first and then
        # dropping bits, rather than converting straight to the output width.
        self.block_float_via_bfp8 = block_float_via_bfp8

        # What the early conversion keeps, by output format: the explicit
        # mantissa bits, and whether getting there rounds. ReLU and the edge
        # mask run between the two stages, so a datum meets the threshold
        # already narrowed.
        self.early_conversion = early_conversion or {}

        # How a Dest write rounds a tie here, so the safety net below narrows
        # the way ``Fpu.src_to_dest`` does. Same value the Fpu is built with:
        # two units rounding differently on one architecture is worse than
        # either rounding wrongly, because only one of them is ever checked.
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

        Without it a Float16 Dest packed to Float32 returns bytes that decode
        to believable numbers for a conversion the hardware refuses. See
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

        Usually Dest's own. With a 32-bit Dest on an architecture whose gasket
        converts first, it reads the output format instead, which is what the
        ReLU threshold is then encoded in.
        """
        if self.gasket_converts_wide_dest and dest_format in DEST_32_BIT_FORMATS:
            return l1_format
        return dest_format

    def check_outlier_promotion(
        self, dest_format: DataFormat, l1_format: DataFormat
    ) -> None:
        """Refuse the 16-bit Dest the harness would have promoted away.

        ``TestConfig`` turns ``dest_acc`` on for an exponent-B input with a
        Float16 output, so the device runs a 32-bit Dest and a Float16_b Dest
        is the tell. Unchecked, the gap looks like an arithmetic bug.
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
    ) -> bytearray:
        """Pack Dest into L1, the T2 half that mirrors the unpacker.

        The early format conversion, then ReLU, then the edge mask, then the
        late conversion to L1. ReLU runs *after* the early narrowing, so a
        datum just above the threshold that narrows onto it is flushed.

        `dest_format` cannot be inferred from `l1_format`: Dest follows the
        *unpacker's* output. Any `stoch_rnd` other than ``No`` warns, including
        ``Fpu``, which randomises the Dest write rather than this block's.
        """
        self.l1.check_dest_format(dest_format)
        self.check_pack_pair(dest_format, l1_format)
        if not is_deterministic(stoch_rnd):
            # Name the stage actually randomised: under Fpu the packer
            # behaves normally and it is the Dest write that drifts, so
            # blaming the packer would send a reader to the wrong block.
            warnings.warn(
                f"{stoch_rnd} cannot be reproduced -- "
                f"{STOCH_RND_EFFECTS[stoch_rnd]}, driven by a device-seeded "
                f"pseudo-random sequence. These bytes are the round-to-nearest "
                f"result, which hardware matches only in expectation: each datum "
                f"may land one ULP of {l1_format} either side. Compare with PCC, "
                f"not exactly.",
                UnmodelledHardwareWarning,
                stacklevel=caller_stacklevel(),
            )
        self.check_outlier_promotion(dest_format, l1_format)
        # Normally already at Dest precision (src_to_dest wrote it there), so this
        # is a no-op then, and a safety net for a caller that bypassed Dest. It
        # rounds with this architecture's tie rule, so the net cannot disagree
        # with the FPU on the one path where it does anything.
        values = to_dest_storage(dest_values, dest_format, bool(self.dest_ties_away))
        pack_src = self.pack_src_format(dest_format, l1_format)
        # The condition the early conversion actually means. Comparing
        # ``pack_src`` against ``dest_format`` says the same thing today only
        # because Float32 Dest to Float32 L1 has a no-op entry; give Int32 an
        # entry and Int32->Int32 would skip what Int32->Int8 applies.
        if self.gasket_converts_wide_dest and dest_format in DEST_32_BIT_FORMATS:
            early = self.early_conversion.get(l1_format)
            if early is not None:
                # The early conversion runs first, so a datum a little above the
                # ReLU threshold that narrows onto it is flushed. Comparing at
                # Dest's width would keep it.
                early_bits, stage_rounds = early
                # A packer that truncates on the way to this output truncates
                # here too. Rounding early would survive the late stage and move
                # the bytes on a path with no effect to justify it.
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
        return self.l1.write(values, l1_format, geometry)

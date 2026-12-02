# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The FPU: it computes, and it writes Dest.

The unpacker and the packer only move and convert. This unit also computes, so
it owns the multiplier's width, the phase decomposition, the pre-carry flush,
and the rounding on every Dest write.

See `README.md`, "The FPU computes".
"""

import warnings
from typing import Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, MathOperation

from ..l1_support import L1Support
from ..storage import (
    DEST_MANTISSA_BITS,
    dest_to_src_storage,
    mantissa_ties,
    to_dest_storage,
    truncate_mantissa,
)
from .fidelity import (
    MemoSlot,
    OperandSplit,
    PhaseMemo,
    fidelity_phases,
    min_normal_exponent,
    pre_carry_dead_lanes,
    warn_unmodelled_split,
)
from .warn import UnmodelledHardwareWarning, caller_stacklevel

#: The element-wise operations the FPU performs on two src registers.
_ELEMENTWISE = {
    MathOperation.Elwadd: lambda a, b: a + b,
    MathOperation.Elwsub: lambda a, b: a - b,
    MathOperation.Elwmul: lambda a, b: a * b,
}


class Fpu:
    """What the FPU computes, and what its writes cost."""

    def __init__(
        self,
        l1: L1Support,
        *,
        mantissa_split: Optional[Tuple[int, int]] = None,
        multiplier_srcA_bits: Optional[int] = None,
        dest_ties_away: Optional[bool] = None,
    ) -> None:
        # Mantissa bits the multiplier takes from each operand per phase, as
        # (srcA, srcB).
        self.mantissa_split = mantissa_split

        # Mantissa bits of srcA the multiplier can reach, which on some
        # architectures is fewer than the register holds. The multiplier's
        # reach, not the register's width: an add still sees all 10.
        self.multiplier_srcA_bits = multiplier_srcA_bits

        # Rounding mode for a 16-bit Dest write: True for ties away from
        # zero, False for ties to even.
        self.dest_ties_away = dest_ties_away

        self.l1 = l1

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def elementwise(
        self, operation: MathOperation, srcA: torch.Tensor, srcB: torch.Tensor
    ) -> torch.Tensor:
        """One element-wise FPU operation on two src registers.

        Computed in a type exact for the operands, so an integer input really
        does integer arithmetic. ``int64``, because torch integers wrap.
        """
        try:
            compute = _ELEMENTWISE[operation]
        except KeyError:
            raise ValueError(
                f"{operation} is not an element-wise FPU operation; this unit "
                f"performs {sorted(o.name for o in _ELEMENTWISE)}."
            ) from None
        if srcA.dtype.is_floating_point != srcB.dtype.is_floating_point:
            # The width below follows srcA alone, so the other operand would be
            # cast across the divide and lose either its fraction or its range.
            # The ALU reads one format family for both src registers anyway, so
            # this pair is not a configuration the device has.
            raise ValueError(
                f"srcA is {srcA.dtype} and srcB is {srcB.dtype}: one float and "
                f"one integer. Both src registers share the ALU's format "
                f"family, so this pair has no hardware to model."
            )
        wide = torch.float32 if srcA.dtype.is_floating_point else torch.int64
        return compute(srcA.to(wide), srcB.to(wide))

    def sum_of_products(
        self, srcB_rows: torch.Tensor, srcA_cols: torch.Tensor
    ) -> torch.Tensor:
        """One matrix multiply, accumulated wider than its operands.

        The network sums at the combined width of both significands, so there
        is no per-product rounding inside one instruction. Rounding between
        them belongs to the Dest write.
        """
        wide = torch.float64 if srcB_rows.dtype.is_floating_point else torch.int64
        return srcB_rows.to(wide) @ srcA_cols.to(wide)

    # ------------------------------------------------------------------
    # The multiplier's fidelity decomposition
    # ------------------------------------------------------------------

    def models_fidelity(self, in_format: DataFormat) -> bool:
        """Whether a multiply on `in_format` decomposes into phases here.

        Needs the architecture's split modelled and the operands float, since
        the decomposition slices a mantissa. Takes the format rather than a
        tensor, because an operation asks while building its pipeline.
        """
        return self.mantissa_split is not None and not in_format.is_integer()

    def phases(self, math_fidelity: MathFidelity) -> range:
        """The phase indices a multiply at `math_fidelity` runs."""
        return fidelity_phases(math_fidelity)

    def warn_split_unmodelled(self, trace_label: str) -> None:
        """Say so when a multiply here falls back to the exact product.

        Silent unless the multiplier is genuinely unmodelled. An integer
        multiply also skips the phase loop but is exact on the device too, so
        warning there would be wrong. See :func:`.warn.caller_stacklevel`.

        `trace_label` names the caller in the warning text, and is a string
        rather than an enum for two reasons. It is not a closed set: the
        operations layer composes ``"eltwise:elwmul"`` and ``"matmul[p0k1]"``
        from a pipeline kind, an operation and face indices. And the closed
        part of it -- datacopy, eltwise, matmul, reuse-dest -- names the
        *pipelines*, which live a layer above this one. Enumerating them here
        would have the blocks importing their own callers. Enumerate it where
        the labels are built instead.
        """
        if self.mantissa_split is not None:
            return
        warn_unmodelled_split(trace_label, self.l1.name)

    def operand_halves(
        self,
        srcA: torch.Tensor,
        srcB: torch.Tensor,
        phase: int,
        memo: Optional[PhaseMemo] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The slice of each operand this architecture's multiplier takes.

        Non-finite operands are carried on the first phase and zeroed on the rest.

        Every phase splits the same two operands, so pass a `memo` to split
        them once per multiply and not once per phase.
        """
        slots = memo.slots(srcA, srcB) if memo is not None else {}
        split = slots.get(MemoSlot.SPLIT)
        if split is None:
            reach = srcA
            if self.multiplier_srcA_bits is not None:
                # Dropped before the split, so the bits the multiplier cannot
                # reach are missing from both halves and no fidelity recovers
                # them.
                reach = truncate_mantissa(srcA, self.multiplier_srcA_bits)
            split = slots[MemoSlot.SPLIT] = OperandSplit(
                reach, srcB, self.mantissa_split
            )
        return split.halves(phase)

    def flush_pre_carry(
        self,
        product: torch.Tensor,
        srcA: torch.Tensor,
        srcB: torch.Tensor,
        dest_format: Optional[DataFormat],
        memo: Optional[PhaseMemo] = None,
    ) -> torch.Tensor:
        """Zero a lane product whose exponent lands below Dest's lowest normal.

        For a product that *is* a lane result. A matmul passes ``None``: its
        products stay inside the network and never become lane results.
        """
        if dest_format is None:
            return product
        min_exponent = min_normal_exponent(dest_format)
        if min_exponent is None:
            return product
        # Which lanes flush depends on the operands, not on the phase.
        slots = memo.slots(srcA, srcB) if memo is not None else {}
        dead = slots.get((MemoSlot.DEAD_LANES, min_exponent))
        if dead is None:
            dead = pre_carry_dead_lanes(srcA, srcB, min_exponent)
            slots[(MemoSlot.DEAD_LANES, min_exponent)] = dead
        return torch.where(dead, torch.zeros_like(product), product)

    def partial_product(
        self,
        srcA: torch.Tensor,
        srcB: torch.Tensor,
        phase: int,
        dest_format: Optional[DataFormat] = None,
        memo: Optional[PhaseMemo] = None,
    ) -> torch.Tensor:
        """One fidelity phase of a multiply: window, multiply, flush.

        The whole phase, so the multiply stays in this unit. A matmul needs the
        halves unmultiplied and does not use it.
        """
        a, b = self.operand_halves(srcA, srcB, phase, memo)
        return self.flush_pre_carry(
            self.elementwise(MathOperation.Elwmul, a, b),
            srcA,
            srcB,
            dest_format,
            memo,
        )

    # ------------------------------------------------------------------
    # Dest
    # ------------------------------------------------------------------

    def src_to_dest(
        self,
        values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        current: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Write a math result into Dest.

        The value is rounded on the way *in*, not on the way out to L1, so a
        multi-pass op that passes `current` to accumulate rounds every pass.
        """
        self.l1.check_dest_format(dest_format)
        if current is not None:
            values = self._accumulate(values, current)
        if self.dest_ties_away is None:
            self._warn_unmodelled_ties(values, dest_format)
        return to_dest_storage(values, dest_format, bool(self.dest_ties_away))

    def _warn_unmodelled_ties(
        self, values: torch.Tensor, dest_format: DataFormat
    ) -> None:
        """Say so when a Dest write lands on a tie and the mode is unknown.

        Quiet until it matters: the two modes agree everywhere except a datum
        landing half an ULP from both neighbours.
        """
        keep = DEST_MANTISSA_BITS.get(dest_format)
        if keep is None or not values.is_floating_point():
            return
        # `any`, not a count: `warnings` keys its once-per-location registry on
        # the message text, so a count that varies with the stimuli defeats the
        # dedupe and emits one warning per Dest write instead of one per site.
        if not bool(mantissa_ties(values, keep).any()):
            return
        warnings.warn(
            f"{self.l1.name}'s rounding mode for a {dest_format} Dest write is "
            f"not modelled, and at least one datum landed exactly on a tie. "
            f"Those were rounded to nearest even, which is IEEE's rule and not "
            f"necessarily this device's -- Blackhole rounds ties away from "
            f"zero. Treat those datums as unverified.",
            UnmodelledHardwareWarning,
            stacklevel=caller_stacklevel(),
        )

    @staticmethod
    def _accumulate(values: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Add a new result to what Dest holds, in a type exact for both.

        The width follows the values, not `dest_format`. Narrowing and
        saturation happen afterwards in :func:`..storage.to_dest_storage`.
        """
        wide = torch.float32 if values.dtype.is_floating_point else torch.int64
        return current.to(wide) + values.to(wide)

    def dest_to_src(
        self,
        dest_values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        src_format: DataFormat = DataFormat.Float16_b,
    ) -> torch.Tensor:
        """Move Dest back into a src register, for an op that reuses its result.

        Dest is wider than a src register, so the round trip is lossy. SrcA and
        SrcB share the layout, so one method serves both.
        """
        return dest_to_src_storage(dest_values, dest_format, src_format)

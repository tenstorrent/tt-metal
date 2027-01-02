# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The FPU, which does the arithmetic and writes Dest.

The unpacker and the packer only move and convert, so this unit alone owns the
multiplier's width, the phase decomposition, the pre-carry flush and the
rounding on every Dest write. See `README.md`, "The FPU computes".
"""

from typing import FrozenSet, Optional, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import BroadcastType, MathFidelity, MathOperation
from helpers.tile_constants import FACE_C_DIM

from ..l1_support import Geometry, L1Support
from ..storage import (
    DEST_MANTISSA_BITS,
    dest_to_src_storage,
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
    scheduled_phases,
    warn_unmodelled_split,
)
from .warn import warn_dest_ties_unmodelled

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
        low_mantissa_src_formats: Optional[FrozenSet[DataFormat]] = None,
        mov_truncates: bool = False,
    ) -> None:
        # Mantissa bits the multiplier takes per phase, as (srcA, srcB).
        self.mantissa_split = mantissa_split

        # Mantissa bits of srcA the *multiplier* reaches, which on some
        # architectures is fewer than the register holds. An add sees all 10.
        self.multiplier_srcA_bits = multiplier_srcA_bits

        # 16-bit Dest write: True for ties away from zero, False for to even,
        # None for an architecture where it is unknown.
        self.dest_ties_away = dest_ties_away

        # Src formats carrying low mantissa bits, so a phase that reads them
        # is worth issuing. None where the FPU runs every requested phase
        # whatever the format.
        self.low_mantissa_src_formats = low_mantissa_src_formats

        # Whether a MOV into a 16-bit Dest truncates. Off, it rounds like
        # any other FPU write.
        self.mov_truncates = mov_truncates

        self.l1 = l1

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def elementwise(
        self, operation: MathOperation, srcA: torch.Tensor, srcB: torch.Tensor
    ) -> torch.Tensor:
        """One element-wise FPU operation on two src registers.

        Computed in a type wide enough to be exact for the operands: ``int64``
        for integers, since torch's narrower integer types wrap.
        """
        try:
            compute = _ELEMENTWISE[operation]
        except KeyError:
            raise ValueError(
                f"{operation} is not an element-wise FPU operation; this unit "
                f"performs {sorted(o.name for o in _ELEMENTWISE)}."
            ) from None
        if srcA.dtype.is_floating_point != srcB.dtype.is_floating_point:
            # The width below follows srcA alone, so the other operand would
            # lose its fraction or its range in the cast.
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

        The network sums at the combined width of both significands, so no
        product rounds inside one instruction. Rounding only happens on the
        Dest write.
        """
        wide = torch.float64 if srcB_rows.dtype.is_floating_point else torch.int64
        return srcB_rows.to(wide) @ srcA_cols.to(wide)

    @staticmethod
    def column_max(srcA_face: torch.Tensor) -> torch.Tensor:
        """GMPOOL: the largest datum down each column of one SrcA face.

        A face pools to one row. It compares and never multiplies, so it has
        no fidelity phases and returns datums SrcA already holds.
        """
        return srcA_face.amax(dim=-2, keepdim=True)

    # ------------------------------------------------------------------
    # The multiplier's fidelity decomposition
    # ------------------------------------------------------------------

    def models_fidelity(self, in_format: DataFormat) -> bool:
        """Whether a multiply on `in_format` decomposes into phases here.

        The decomposition slices a mantissa, so it needs float operands and a
        modelled split. It takes a format rather than a tensor because an
        operation asks this while it is still building its pipeline.
        """
        return self.mantissa_split is not None and not in_format.is_integer()

    def phases(
        self,
        math_fidelity: MathFidelity,
        srcA_format: Optional[DataFormat] = None,
        srcB_format: Optional[DataFormat] = None,
    ) -> Sequence[int]:
        """The phase indices a multiply at `math_fidelity` runs.

        With both src formats named, an architecture that skips the phases a
        narrow operand cannot feed returns only the ones it issues.
        """
        low = self.low_mantissa_src_formats
        if low is None or srcA_format is None or srcB_format is None:
            return fidelity_phases(math_fidelity)
        return scheduled_phases(math_fidelity, srcA_format in low, srcB_format in low)

    def warn_split_unmodelled(self, trace_label: str) -> None:
        """Say so when a multiply here falls back to the exact product.

        Stays silent unless the multiplier really is unmodelled. An integer
        multiply also skips the phase loop, but it is exact on the device too.

        `trace_label` is a string rather than an enum. The operations layer
        builds it (``"matmul[p0k1]"``), and its name part comes from the
        *pipelines*, which live one layer up. Listing them here would mean the
        blocks importing their own callers.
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

        Non-finite operands are carried on the first phase and zeroed on the
        rest. Every phase splits the same two operands, so pass a `memo` to
        split them once per multiply rather than once per phase.
        """
        slots = memo.slots(srcA, srcB) if memo is not None else {}
        split = slots.get(MemoSlot.SPLIT)
        if split is None:
            reach = srcA
            if self.multiplier_srcA_bits is not None:
                # Truncated before the split, so the unreachable bits are
                # missing from both halves and no fidelity can recover them.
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

        Only for a product that is itself a lane result. A matmul passes
        ``None``, since its products stay inside the network. See `README.md`,
        "the pre-carry rule".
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

        It covers the whole phase so the multiply stays inside this unit. A
        matmul needs the halves before they are multiplied, so it does not use
        this.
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
        *,
        mov: bool = False,
    ) -> torch.Tensor:
        """Write a math result into Dest.

        Rounded on the way *in*, not on the way out to L1, so a multi-pass op
        passing `current` to accumulate rounds on every pass. `mov` marks the
        write as a MOVA2D or MOVB2D, which drops the low bits instead where
        `mov_truncates` is set.
        """
        self.l1.check_dest_format(dest_format)
        if current is not None:
            values = self._accumulate(values, current)
        keep = DEST_MANTISSA_BITS.get(dest_format)
        if mov and self.mov_truncates and keep is not None:
            # On the Dest grid now, so the rounding below has nothing to round.
            values = truncate_mantissa(values, keep)
        warn_dest_ties_unmodelled(
            values, dest_format, self.dest_ties_away, self.l1.name
        )
        return to_dest_storage(values, dest_format, self.dest_ties_away)

    @staticmethod
    def _accumulate(values: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        """Add a new result to what Dest holds, in a type exact for both.

        The width follows the values, not `dest_format`, so a result carried in
        more than fp32 keeps it here. Narrowing to fp32 first would round the
        result and then round the sum, where the hardware rounds once, on the
        way out through :func:`..storage.to_dest_storage`.
        """
        wide = (
            torch.promote_types(values.dtype, torch.float32)
            if values.dtype.is_floating_point
            else torch.int64
        )
        return current.to(wide) + values.to(wide)

    @staticmethod
    def broadcast(
        values: torch.Tensor, broadcast_type: BroadcastType, geometry: Geometry
    ) -> torch.Tensor:
        """Each tile of `values` as the FPU reads it broadcast.

        A scalar broadcast repeats the tile's first datum. A column broadcast
        repeats column 0 of the left face in each row of faces, and a row
        broadcast repeats row 0 of the top face in each column of faces. It
        moves values and never rounds.
        """
        if broadcast_type == BroadcastType.None_:
            return values
        rows, columns = geometry.face_grid
        tiles = values.reshape(-1, rows, columns, geometry.face_r_dim, FACE_C_DIM)
        if broadcast_type == BroadcastType.Scalar:
            source = tiles[:, :1, :1, :1, :1]
        elif broadcast_type == BroadcastType.Column:
            source = tiles[:, :, :1, :, :1]
        else:
            source = tiles[:, :1, :, :1, :]
        return source.expand_as(tiles).reshape(values.shape)

    def dest_to_src(
        self,
        dest_values: torch.Tensor,
        dest_format: DataFormat = DataFormat.Float32,
        src_format: DataFormat = DataFormat.Float16_b,
    ) -> torch.Tensor:
        """Move Dest back into a src register, for an op that reuses its result.

        This is lossy because Dest is wider. SrcA and SrcB share the layout, so
        one method serves both.
        """
        return dest_to_src_storage(dest_values, dest_format, src_format)

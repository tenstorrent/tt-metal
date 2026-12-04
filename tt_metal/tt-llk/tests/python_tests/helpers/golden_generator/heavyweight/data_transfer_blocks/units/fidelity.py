# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The FPU multiplier's fidelity decomposition.

The multiplier is narrower than a src datum, so a multiply runs several times
over different slices of the operands' mantissas and the partial products are
added up. ``MathFidelity`` chooses how many phases run. See `README.md`,
"units/fidelity.py in full".
"""

import warnings
from enum import Enum, auto
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, format_dict

from ..storage import truncate_mantissa
from .warn import UnmodelledHardwareWarning, caller_stacklevel

#: How many phases a multiply runs at each fidelity.
FIDELITY_PHASES = {
    MathFidelity.LoFi: 1,
    MathFidelity.HiFi2: 2,
    MathFidelity.HiFi3: 3,
    MathFidelity.HiFi4: 4,
}


class MantissaHalf(Enum):
    """Which slice of an operand's mantissa a fidelity phase multiplies."""

    HIGH = auto()
    LOW = auto()


class MemoSlot(Enum):
    """What a :class:`PhaseMemo` keeps for one operand pair."""

    SPLIT = auto()
    DEAD_LANES = auto()


#: Which half of each operand a phase multiplies, in the order the FPU runs
#: them. Biggest term first, so stopping early drops the smallest terms.
PHASE_OPERAND_HALVES = (
    (MantissaHalf.HIGH, MantissaHalf.HIGH),  # all LoFi runs
    (MantissaHalf.LOW, MantissaHalf.HIGH),
    (MantissaHalf.HIGH, MantissaHalf.LOW),
    (MantissaHalf.LOW, MantissaHalf.LOW),  # only HiFi4 pays for it
)


def scheduled_phases(
    math_fidelity: MathFidelity, srcA_wide: bool, srcB_wide: bool
) -> Tuple[int, ...]:
    """The phases an FPU issues when a narrow src has no low bits to feed one.

    Phase 1 reads srcA's low mantissa bits, phase 2 srcB's and phase 3 both, so
    an operand whose format carries none drops the phases that would read it.
    Mirrors ``math_fidelity_schedule`` in Quasar's ``cmath_common.h``.
    """
    requested = FIDELITY_PHASES[math_fidelity]
    phases = [0]
    if srcA_wide and requested > 1:
        phases.append(1)
    if srcB_wide and requested > 2:
        phases.append(2)
    if srcA_wide and srcB_wide and requested > 3:
        phases.append(3)
    return tuple(phases)


def fidelity_phases(math_fidelity: MathFidelity) -> range:
    """The phase numbers to loop over for a multiply at `math_fidelity`.

    **Every phase multiplies the original srcA and srcB**, not what the phase
    before produced. Chaining them zeroes every phase after the first, and the
    answer still looks plausible.
    """
    return range(FIDELITY_PHASES[math_fidelity])


def warn_unmodelled_split(trace_label: str, arch_name: str) -> None:
    """Warn that this architecture's multiply is the exact product.

    The "HiFi4 included" in the message is intentional. The per-phase masks
    never reach SrcA's least significant bit, so no fidelity is exact on the
    device.
    """
    warnings.warn(
        f"{arch_name} computes {trace_label} as an exact product: this "
        f"architecture's per-phase mantissa split is not modelled, so "
        f"math_fidelity is ignored and the result is more accurate than the "
        f"device at every fidelity, HiFi4 included. Treat it as a reference, "
        f"not as an exact golden.",
        UnmodelledHardwareWarning,
        stacklevel=caller_stacklevel(),
    )


def split_mantissa(
    values: torch.Tensor, keep_bits: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split into (high, low) at `keep_bits` explicit mantissa bits.

    The low half is computed as ``value - high`` rather than by masking bits.
    The implicit leading 1 belongs to the high half, so the masked-off mantissa
    bits alone are not the remainder.
    """
    high = truncate_mantissa(values, keep_bits)
    return high, values.to(torch.float32) - high


class OperandSplit:
    """Both operands of one multiply, split once into the halves phases pick from.

    Every phase multiplies the original srcA and srcB, so the four halves and
    the non-finite lanes are the same for all of them.
    """

    def __init__(
        self, srcA: torch.Tensor, srcB: torch.Tensor, split: Tuple[int, int]
    ) -> None:
        a_bits, b_bits = split
        halves = (MantissaHalf.HIGH, MantissaHalf.LOW)
        self._a = dict(zip(halves, split_mantissa(srcA, a_bits)))
        self._b = dict(zip(halves, split_mantissa(srcB, b_bits)))
        self._srcA = srcA.float()
        self._srcB = srcB.float()
        self._bad_a = ~torch.isfinite(self._srcA)
        self._bad_b = ~torch.isfinite(self._srcB)
        self._any_bad = bool(self._bad_a.any()) or bool(self._bad_b.any())

    def halves(self, phase: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """The slice of each operand that fidelity `phase` multiplies."""
        a_half, b_half = PHASE_OPERAND_HALVES[phase]
        a, b = self._a[a_half], self._b[b_half]
        if not self._any_bad:
            return a, b
        # Non-finite datums pass through as-is on phase 0 and are zeroed on later
        # phases, so each one reaches the result exactly once. See `README.md`,
        # "Infinities and NaNs", for why zeroing the low half alone is not
        # enough.
        if phase == 0:
            return (
                torch.where(self._bad_a, self._srcA, a),
                torch.where(self._bad_b, self._srcB, b),
            )
        return (
            torch.where(self._bad_a, torch.zeros_like(a), a),
            torch.where(self._bad_b, torch.zeros_like(b), b),
        )


class PhaseMemo:
    """What the phases of one multiply share, kept from one phase to the next.

    Holds one operand pair. A different pair, or the same tensors modified in
    place, clears it, so a stale entry is never read.
    """

    def __init__(self) -> None:
        self._pair = None
        self._slots: Dict = {}

    def slots(self, srcA: torch.Tensor, srcB: torch.Tensor) -> Dict:
        """The cache for this operand pair, emptied if the pair is a new one."""
        versions = (srcA._version, srcB._version)
        pair = self._pair
        if (
            pair is None
            or pair[0] is not srcA
            or pair[1] is not srcB
            or pair[2] != versions
        ):
            self._pair = (srcA, srcB, versions)
            self._slots = {}
        return self._slots


def ieee_exponent(values: torch.Tensor) -> torch.Tensor:
    """The exponent an IEEE float stores for each value.

    ``torch.frexp`` returns a significand in [0.5, 1), so its exponent is one
    above the field the FP lane carries.
    """
    _, exponent = torch.frexp(values.to(torch.float32))
    return exponent - 1


@lru_cache(maxsize=None)
def min_normal_exponent(dest_format: DataFormat) -> Optional[int]:
    """Lowest exponent the Dest format holds as a normal, or None if integer.

    Read with the same :func:`ieee_exponent` the flush rule compares against,
    so the two cannot drift apart.
    """
    dtype = format_dict[dest_format]
    if not dtype.is_floating_point:
        return None
    return int(ieee_exponent(torch.tensor(torch.finfo(dtype).smallest_normal)))


def non_finite_lanes(srcA: torch.Tensor, srcB: torch.Tensor) -> torch.Tensor:
    """Lanes where either operand is an infinity or a NaN.

    ``frexp`` reports exponent 0 for these, which looks like a magnitude near
    2^-1, and both the split and the flush rules assume finite operands.
    """
    return ~(torch.isfinite(srcA.float()) & torch.isfinite(srcB.float()))


def pre_carry_dead_lanes(
    srcA: torch.Tensor, srcB: torch.Tensor, min_exponent: int
) -> torch.Tensor:
    """Lanes whose product the pre-carry rule flushes.

    The FPU adds the two *stored* exponents and compares that against the
    floor, before the mantissa product can carry, so the test is one binade
    pessimistic and flushes lanes whose exact product would have been normal.
    It depends only on the operands, so it is computed once per multiply.
    """
    # Without the guard, frexp's exponent 0 for a non-finite operand reads as
    # ~2^-1 and Inf * b flushes to zero for any small |b|.
    pre_carry = ieee_exponent(srcA) + ieee_exponent(srcB)
    return (pre_carry < min_exponent) & ~non_finite_lanes(srcA, srcB)

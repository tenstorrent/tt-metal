# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The warning this package raises, and who it blames.

It imports only :mod:`..storage`, which imports nothing from this package, so
any unit can use it without the units that raise it having to import each
other.
"""

import inspect
import os
import warnings
from typing import Optional

import torch
from helpers.format_config import DataFormat

from ..storage import DEST_MANTISSA_BITS, mantissa_ties


# RuntimeWarning, not UserWarning: pytest.ini ignores UserWarning suite-wide,
# so one would reach nobody while pytest.warns still passed.
class UnmodelledHardwareWarning(RuntimeWarning):
    """A hardware behaviour this golden knowingly does not reproduce."""


#: Frames inside this package are internal plumbing. A warning raised in one of
#: them is about something the caller outside the package asked for. Public
#: because a test legitimately needs the same boundary this module reasons about.
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

#: The whole heavyweight golden, one level further out. Not the blame boundary,
#: which stops at the blocks, but the scope a rule about this package covers.
HEAVYWEIGHT_ROOT = os.path.dirname(PACKAGE_ROOT)


def caller_stacklevel() -> int:
    """The ``stacklevel`` that blames the first frame outside the golden.

    Call it from the function that calls :func:`warnings.warn`::

        warnings.warn(..., UnmodelledHardwareWarning, stacklevel=caller_stacklevel())

    The level is counted rather than hard-coded. A constant assumes a fixed
    number of wrappers between a unit and the caller, and if that number is
    wrong nothing fails, the warning just points at the wrong file. See
    `README.md`, "Who a warning blames".

    The boundary is the whole golden and not the blocks alone, so a warn site
    in ``operations/`` blames its caller rather than itself. Stopping at the
    blocks worked only while every warn site lived inside them.
    """
    frame = inspect.currentframe()
    if frame is None:
        # No frame support: blame our caller, inside the unit that raised.
        return 2
    # f_back is the frame that will call warnings.warn, which is level 1.
    frame, level = frame.f_back, 1
    while frame is not None:
        if not os.path.realpath(frame.f_code.co_filename).startswith(HEAVYWEIGHT_ROOT):
            return level
        frame, level = frame.f_back, level + 1
    return level


def warn_dest_ties_unmodelled(
    values: torch.Tensor,
    dest_format: DataFormat,
    ties_away: Optional[bool],
    arch_name: str,
) -> None:
    """Warn if this Dest write can observe a rounding mode nobody has measured.

    ``ties_away=None`` is the deliberate "unknown". Both writers of Dest, the
    FPU and the packer, gate on it here rather than each deciding for itself.
    It stays quiet until it matters, because the two modes agree except on a
    datum landing half an ULP from both neighbours.
    """
    if ties_away is not None:
        return
    keep = DEST_MANTISSA_BITS.get(dest_format)
    if keep is None:
        return
    # to_dest_storage accepts a bare sequence, and this runs before it.
    values = torch.as_tensor(values)
    if not values.is_floating_point():
        return
    # Use `any` rather than a count. `warnings` dedupes on the message
    # text, so a count that changes with the stimuli would warn on every
    # Dest write.
    if not bool(mantissa_ties(values, keep).any()):
        return
    warnings.warn(
        f"{arch_name}'s rounding mode for a {dest_format} Dest write is "
        f"not modelled, and at least one datum landed exactly on a tie. "
        f"Those were rounded to nearest even, which is IEEE's rule and not "
        f"necessarily this device's (Blackhole rounds ties away from "
        f"zero). Treat those datums as unverified.",
        UnmodelledHardwareWarning,
        stacklevel=caller_stacklevel(),
    )


__all__ = [
    "UnmodelledHardwareWarning",
    "caller_stacklevel",
    "warn_dest_ties_unmodelled",
]

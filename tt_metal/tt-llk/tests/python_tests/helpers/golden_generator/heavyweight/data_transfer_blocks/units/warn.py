# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The warning this package raises, and who it blames.

It imports nothing from this package, so any unit can use it without the
three units that raise it having to import each other.
"""

import inspect
import os


# RuntimeWarning, not UserWarning: pytest.ini ignores UserWarning suite-wide,
# so one would reach nobody while pytest.warns still passed.
class UnmodelledHardwareWarning(RuntimeWarning):
    """A hardware behaviour this golden knowingly does not reproduce."""


#: Frames inside this package are internal plumbing. A warning raised in one of
#: them is about something the caller outside the package asked for.
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def caller_stacklevel() -> int:
    """The ``stacklevel`` that blames the first frame outside this package.

    Call it from the function that calls :func:`warnings.warn`::

        warnings.warn(..., UnmodelledHardwareWarning, stacklevel=caller_stacklevel())

    The level is counted rather than hard-coded. A constant assumes a fixed
    number of wrappers between a unit and the caller, and if that number is
    wrong nothing fails, the warning just points at the wrong file. See
    `README.md`, "Who a warning blames".
    """
    frame = inspect.currentframe()
    if frame is None:
        # No frame support: blame our caller, inside the unit that raised.
        return 2
    # f_back is the frame that will call warnings.warn, which is level 1.
    frame, level = frame.f_back, 1
    while frame is not None:
        if not os.path.realpath(frame.f_code.co_filename).startswith(_PACKAGE_ROOT):
            return level
        frame, level = frame.f_back, level + 1
    return level


__all__ = ["UnmodelledHardwareWarning", "caller_stacklevel"]

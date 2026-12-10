# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Typed exceptions for an op's support check.

An op's ``validate()`` raises one of these when it refuses a call it does not support:

- ``UnsupportedAxisValue``: a property of the call (its dtype, layout, placement, ...) has a value
  outside the op's ``SUPPORTED`` set.
- ``ExcludedCell``: a combination of supported values that the op refuses through ``EXCLUSIONS``.

Both subclass ``NotImplementedError``, so ``except NotImplementedError`` handlers keep working. Being
typed lets a caller tell a deliberate refusal from a defect by ``isinstance`` instead of by the wording
of the message.
"""


class SupportRefusal(NotImplementedError):
    """Base: the op deliberately refuses this call."""


class UnsupportedAxisValue(SupportRefusal):
    """A property of the call has a value outside the op's SUPPORTED set."""


class ExcludedCell(SupportRefusal):
    """A combination of supported values that the op refuses through EXCLUSIONS."""

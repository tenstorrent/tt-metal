# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Support-refusal exception types for ttnn.bringup.ds41.rms_norm, mhc_pre and mhc_post (a copy of ../_contract.py).

Where ttnn ships ``ttnn.operations._op_contract`` (the llk_helper_library branch), these ARE its classes (same
objects, so ``isinstance`` checks in the eval harness keep working). Where it does not (main), the same hierarchy is
defined here: ``SupportRefusal(NotImplementedError)`` with ``UnsupportedAxisValue`` and ``ExcludedCell`` under it.
The forks' Python and their nanobind exception translators import from this module only.
"""

try:
    from ttnn.operations._op_contract import ExcludedCell, SupportRefusal, UnsupportedAxisValue
except ImportError:  # main has no _op_contract.py

    class SupportRefusal(NotImplementedError):
        """Base: the op deliberately refuses this input under the registry contract."""

    class UnsupportedAxisValue(SupportRefusal):
        """An axis value is outside the op's SUPPORTED set."""

    class ExcludedCell(SupportRefusal):
        """A cell inside SUPPORTED that the op refuses via EXCLUSIONS."""


__all__ = ["SupportRefusal", "UnsupportedAxisValue", "ExcludedCell"]

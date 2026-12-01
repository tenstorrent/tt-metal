# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The hardware helpers of the Python reference (activation keys and kernel defines, strip widths, out-tile bytes,
KDIR, the SFPU cycle tables): automatmul._pyref._hw, under its old name for the probes and tests that use it."""
import sys

from ._pyref import _hw as _m

sys.modules[__name__] = _m

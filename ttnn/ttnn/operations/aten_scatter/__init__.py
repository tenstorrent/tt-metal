# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_scatter: PyTorch's index-driven in-place writes on device, one native program per call."""

from .aten_scatter import EXCLUSIONS, INPUT_TAGGERS, SUPPORTED, aten_scatter, validate

__all__ = ["aten_scatter", "validate", "INPUT_TAGGERS", "SUPPORTED", "EXCLUSIONS"]

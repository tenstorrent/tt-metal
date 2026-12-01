# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Small helpers shared by the TT modules."""

from __future__ import annotations

import ttnn
from models.tt_dit.encoders.transformer import TransformerContext


def round_up(x: int, multiple: int) -> int:
    return -(-x // multiple) * multiple


def single_device_ctx(device: ttnn.Device) -> TransformerContext:
    """A tt_dit transformer context with no tensor, sequence or FSDP parallelism."""
    return TransformerContext(device=device, tp_axis=None, ccl_manager=None, sp_axis=None, fsdp_axis=None)

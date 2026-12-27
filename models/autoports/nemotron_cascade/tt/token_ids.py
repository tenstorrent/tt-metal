# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Keep every host-provided token within the banked embedding tables."""

import torch


def validate_ids(tokens, positions=None):
    """Check before narrowing to int32. Inactive decode IDs are replaced with zero."""
    if tokens.dtype not in (torch.int32, torch.int64) or tokens.device.type != "cpu":
        raise ValueError("Expected CPU int32 or int64 token IDs")
    if positions is None:
        values = tokens.numpy()
        if values.size and (values.min() < 0 or values.max() >= 131072):
            raise ValueError("Prompt token outside the Cascade vocabulary")
    else:
        for token, pos in zip(tokens.flatten().tolist(), positions.flatten().tolist(), strict=True):
            if pos >= 0 and not 0 <= token < 131072:
                raise ValueError("Decode token outside the Cascade vocabulary")

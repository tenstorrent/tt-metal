# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import ttnn


@dataclass
class PrefillChunk:
    """Rows ``[start, start + rows)`` of a prefill, which are also their cache indices, and their
    M-RoPE ``cos``, ``sin`` ``[1, 1, rows, head_dim]``: the rotary op reads its table from row 0."""

    start: int
    rows: int
    cos: ttnn.Tensor
    sin: ttnn.Tensor

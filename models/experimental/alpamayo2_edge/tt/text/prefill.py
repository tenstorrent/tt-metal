# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import ttnn
from models.experimental.alpamayo2_edge.tt.text.model_config import prefill_chunk_spans


@dataclass
class PrefillChunk:
    """Rows ``[start, start + rows)`` of a prefill, which are also their cache indices, and their
    M-RoPE ``cos``, ``sin`` ``[1, 1, prefill_table_rows, head_dim]``: the rotary op reads its table from row 0."""

    start: int
    rows: int
    cos: ttnn.Tensor
    sin: ttnn.Tensor


def prefill_chunks(rows: int, chunk_rows: int, cos: list[ttnn.Tensor], sin: list[ttnn.Tensor]) -> list[PrefillChunk]:
    """The chunks of a ``rows``-row prefill (``prefill_chunk_spans``) with each one's device rotary tables, as
    ``host_prefill_tables`` splits them."""
    return [
        PrefillChunk(start, n, c, s)
        for (start, n), c, s in zip(prefill_chunk_spans(rows, chunk_rows), cos, sin, strict=True)
    ]

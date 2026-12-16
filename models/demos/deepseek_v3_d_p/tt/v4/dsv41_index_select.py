# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Local V4.1 Flash prefill selection at an index source."""

import ttnn


def select_index_keys(scores: ttnn.Tensor, *, start: int) -> ttnn.Tensor:
    """Select from [queries, capacity] scores for consecutive queries starting at absolute token start.

    Columns are ratio-two compressed positions from zero, finite where visible.
    Share the returned [queries, 512] INT32 tensor across the source's readers
    (PrefillRole.topk_source). Valid positions ascend, then -1 fills the tail.
    """
    if type(start) is not int or start < 0 or len(scores.shape) != 2 or min(scores.shape) < 1:
        raise ValueError("Expected nonnegative start and nonempty [queries, capacity] scores")
    rows, width = scores.shape
    end = start + rows
    if width < end // 2 or end > 2**24 or width > 2**23:
        raise ValueError("Expected complete compressed history and exactly representable FP32 positions")
    if scores.dtype not in (ttnn.float32, ttnn.bfloat16):
        raise ValueError("Expected BF16 or FP32 scores")

    def positions(first: int, stop: int, step: int = 1) -> ttnn.Tensor:
        return ttnn.arange(first, stop, step, dtype=ttnn.float32, device=scores.device(), layout=ttnn.TILE_LAYOUT)

    query = ttnn.reshape(positions(start, end), (rows, 1))
    # Key i is visible when its second token (2*i+1) has arrived.
    if end // 2 <= 512:
        selected = positions(0, 512)
    else:
        visible = ttnn.le(positions(1, 2 * width, 2), query)
        logits = ttnn.typecast(ttnn.to_layout(scores, ttnn.TILE_LAYOUT), ttnn.float32)
        masked = ttnn.where(visible, logits, float("-inf"))
        # Frozen 554541d6bae lowest_index_topk takes the earliest ties at
        # the threshold. topk_large_indices leaves those ties to the network.
        _, ranked = ttnn.sort(masked, descending=True, stable=True)
        selected, _ = ttnn.sort(ttnn.typecast(ranked[:, :512], ttnn.float32))

    # All masked columns follow the visible prefix, even in index order.
    valid = ttnn.le(positions(1, 1024, 2), query)
    return ttnn.typecast(ttnn.where(valid, selected, -1.0), ttnn.int32)

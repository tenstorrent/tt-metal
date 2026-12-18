# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure effects of replacing consecutive TP4 history banks and page ranges."""

from functools import partial

import torch

from ..tt.hybrid_layout import BLOCK, BUFFER_COUNT, GROUPS, WINDOW
from .substitution import check


def region(pages, tokens):
    """Select the most recent complete pages, ordered by group, excluding null pages."""
    if tokens < BLOCK or tokens % BLOCK or tokens > pages.shape[1] * BLOCK or len(pages) != GROUPS:
        raise ValueError("Expected a whole number of visible pages per group")
    n = tokens // BLOCK
    indices = pages[:, -n:]
    expected = torch.zeros_like(indices, dtype=torch.bool)
    expected[:-1, : max(0, n - WINDOW // BLOCK)] = True
    if not torch.equal(indices == 0, expected):
        raise ValueError("Expected a page-aligned sliding window and a full global history")
    active = indices[~expected].long()
    if (active <= 0).any() or len(active.unique()) != len(active):
        raise ValueError("Every visible history page must be distinct")
    return active


def study(saved, substitute, pages, upload, run, original, all_corrected):
    assert len(saved) == len(substitute) == BUFFER_COUNT
    length = pages.shape[1] * BLOCK
    active = region(pages, length)
    for i in range(BUFFER_COUNT):
        # The two sources must agree outside every visible prefix page.
        restored = substitute[i].clone()
        restored.index_copy_(1, active, saved[i].index_select(1, active))
        assert torch.equal(restored.view(torch.int16), saved[i].view(torch.int16))

    def verify(label, expected):
        torch.testing.assert_close(run(label), expected, rtol=0, atol=0)

    for edge in (0, BUFFER_COUNT):
        order = list(range(BUFFER_COUNT))
        if edge:
            order.reverse()
        for i in order:
            upload(i, substitute[i])
            lo, hi = (i, BUFFER_COUNT) if edge else (0, i + 1)
            label = f"visits=[{lo*GROUPS},{hi*GROUPS})"
            if hi - lo == BUFFER_COUNT:
                verify(label, all_corrected)
            else:
                run(label)
        for i in order:
            upload(i, saved[i])
        verify(f"reset_{edge}", original)

    for count in (128, 256, 512, 1024, 4096, 16384):
        ids = region(pages, count)
        for i in range(BUFFER_COUNT):
            sample = saved[i].clone()
            sample.index_copy_(1, ids, substitute[i].index_select(1, ids))
            upload(i, sample)
        run(f"last={count}")
    for i in range(BUFFER_COUNT):
        upload(i, saved[i])
    verify("reset_end", original)


if __name__ == "__main__":
    from ..tt.wide.sweep import main

    main(partial(check, study=study))

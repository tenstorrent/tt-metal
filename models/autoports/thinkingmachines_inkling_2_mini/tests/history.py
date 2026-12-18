# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic scattered physical page leases for offline adapter checks."""

from math import ceil

import torch

from ..tt.hybrid_layout import BLOCK, GROUPS, VISIT_COUNT, WINDOW


class History:
    """Provide vLLM-shaped pages for sequential streams and explicit forks.

    Local block IDs rotate across groups when they leave the window.
    The global group keeps its own unchanging full-history IDs.
    """

    def __init__(self, context, chunk, users=1, *, hybrid=False):
        if not 1 <= users <= 16 or chunk < 1 or context < 1:
            raise ValueError((context, chunk, users))
        width = ceil(context / BLOCK)
        local = min(width, ceil((WINDOW - 1 + chunk) / BLOCK) + 1)
        per_user = width + ((GROUPS - 1) * local if hybrid else 0)
        self.count = users * per_user + 1
        self.hybrid = hybrid
        self.context = context
        self.chunk = chunk
        permutation = torch.randperm(self.count - 1, generator=torch.Generator().manual_seed(271828)).int() + 1
        physical = permutation.reshape(users, per_user)
        pages = physical[:, :width]
        if hybrid:
            col = torch.arange(width)
            # Recycle with another group only after all overlapping queries
            # have retired. One live local range touches <= local pages.
            group = (torch.arange(GROUPS - 1)[:, None] + col // local) % (GROUPS - 1)
            indices = width + group * local + col % local
            pages = torch.cat((physical[:, indices], pages[:, None, :]), dim=1)
        self.pages = pages

    def allocate(self, model):
        shape = (self.count, 2, BLOCK, 128)
        if self.hybrid:
            return model.allocate_kv_cache_per_layer([(shape, torch.bfloat16, i // GROUPS) for i in range(VISIT_COUNT)])
        return model.allocate_kv_cache(shape, torch.bfloat16, VISIT_COUNT)

    def share(self, parent, child, boundary):
        if boundary % BLOCK or not 0 < boundary <= self.context or child == parent:
            raise ValueError("Require an independent branch at a complete page")
        n = boundary // BLOCK
        self.pages[child, ..., :n] = self.pages[parent, ..., :n]

    def inputs(self, starts, ends, users=(0,)):
        """Active ranges are half-open. Inactive rows have start=-1, end=0."""
        if len(starts) != len(ends) or len(starts) != len(users):
            raise ValueError("Inconsistent active ranges")
        pages = self.pages[list(users)].clone()
        for row, (lo, hi) in enumerate(zip(starts, ends)):
            if (lo, hi) == (-1, 0):
                pages[row].zero_()
                continue
            if not 0 <= lo < hi <= self.context or hi - lo > self.chunk:
                raise ValueError((lo, hi, self.chunk, self.context))
            pages[row, ..., ceil(hi / BLOCK) :] = 0
            if self.hybrid:
                pages[row, :-1, : max(0, lo - WINDOW + 1) // BLOCK] = 0
        if self.hybrid:
            groups = pages.unbind(1)
            return dict(page_table=groups[0], page_tables_per_layer=list(groups) * (VISIT_COUNT // GROUPS))
        return dict(page_table=pages)

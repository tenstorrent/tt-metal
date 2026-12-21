# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The block verify step's on-device verdict (``model.block_accept``) against the host rule, on random packets."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tt.common import RM, TL, TPContext
from models.experimental.glm53.tt.decode.model import B_NFORCE, block_accept, block_packet


def _want(y, drafts, n_force):
    n = 0
    while n < len(drafts) and (n < n_force or drafts[n] == y[n]):
        n += 1
    return n


@pytest.mark.parametrize("T", [8, 4])
def test_block_accept(column, T) -> None:
    ctx = TPContext(column)
    k = T - 1
    iota = lambda m: ctx.upload(torch.arange(m, dtype=torch.float32).reshape(1, 1, 1, m), ttnn.float32, TL)
    iota_k, iota_t = iota(k), iota(T)
    g = torch.Generator().manual_seed(T)
    for case in range(40):
        y = torch.randint(0, 154880, (T,), generator=g)
        hits = int(torch.randint(0, T, (1,), generator=g))  # drafts matching y up to here, then random
        drafts = [int(y[j]) if j < hits else int(torch.randint(0, 154880, (1,), generator=g)) for j in range(k)]
        n_force = int(torch.randint(0, T, (1,), generator=g)) if case % 3 == 0 else 0
        pos = int(torch.randint(0, 4000, (1,), generator=g))
        pkt = block_packet([5] + drafts, pos, n_force=n_force, block=T)
        assert int(pkt[0, 0, 0, B_NFORCE]) == n_force
        n, nxt, nxt_pos = block_accept(
            ctx.upload(y.to(torch.int32).reshape(1, 1, 1, T), ttnn.int32, RM),
            ctx.upload(pkt, ttnn.int32, RM),
            iota_k,
            iota_t,
        )
        got = [int(ctx.download(v).flatten()[0]) for v in (n, nxt, nxt_pos)]
        want_n = _want(y.tolist(), drafts, n_force)
        assert got == [want_n, int(y[want_n]), pos + 1 + want_n], (case, got, want_n, y.tolist(), drafts, n_force)

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph2 (track apc): P's host state for a chunk that starts at a resume point h > 0 (a prefix-cache hit), the parts the store's views
and the APC's restores do not cover (state/pone_apc_resume_contract.md).

``seed_history``: P's Engram tails of the chunk at h are the compressed ids of the 3 positions before h, read from the slot's id history
(DS41DeviceState.note_tokens / device_engram); a slot that held another request's prompt (or none) would hash stale ids. The history
[0, h) is set from the request's tokens (image positions take the Engram sentinel, as note_tokens writes them on the live path) and the
tails marked host-current, so the chunk's own note_tokens (host path) or the device path's hand-over (ENGRAM_DEVICE) recomputes the tails
from it. Host only, no ttnn.
"""

from __future__ import annotations

import torch


def seed_history(state, tokens, h: int, image_spans=None, sentinel: int | None = None) -> int:
    """``state``: P's DS41DeviceState of the slot the request runs in; ``tokens``: the request's ids from position 0 (at least to h);
    ``image_spans``: [(offset, length, ...)] of the request's images (vLLM's), ``sentinel``: the id P's vision path writes at image positions
    (vision_p's Engram sentinel; required with spans). -> positions seeded."""
    h = int(h)
    if h <= 0:
        return 0
    t = torch.as_tensor(tokens).reshape(-1)
    assert t.numel() >= h, (t.numel(), h)
    ids = t[:h].long().clone()
    if image_spans:
        assert sentinel is not None, "image spans need P's Engram sentinel (vision_p)"
        for o, n, *_ in image_spans:
            o, n = int(o), int(n)
            if o < h:
                ids[o : min(o + n, h)] = int(sentinel)
    if state.history is None:
        state.history = torch.zeros(int(state.max_seq), dtype=torch.int64)
    state.history[:h] = ids
    state.engram_where = (
        "host"  # (the device path, ENGRAM_DEVICE, takes the host history over at its next chunk: device_engram)
    )
    return h

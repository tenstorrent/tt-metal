# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The books of the paged KV store are the plugin's (``vllm_tt_plugin.hy4.store``: the pool's frames, the
conversations, the budget and its evictions, the binding of the decode rows, the copy pairs of a workbench prefill, the
prefix index; moved there with the serving loop, see ``fused/serve/_plugin.py``). Every name of that module is this
module's, the same object.

What stays here is the DEVICE's part: ``KvStore`` below is the plugin's with the byte tables of the pool tensors
(``frames.Geometry``: the address arithmetic the kernels share) for the engines and tests of this directory, which
write a table tensor themselves. The serving loop does not use it: it hands an engine the frame lists
(``tables()["frames"]``) and the model makes its own tables from them (``DecodeModel.set_tables``).
"""

from __future__ import annotations

from models.experimental.hy4_preview.fused.kv_store.frames import (
    FRAME_TOKENS,
    INDEX,
    KINDS,
    LATENT,
    PERIOD,
    TABLE_FRAMES,
    UNMAPPED,
    Geometry,
)
from models.experimental.hy4_preview.fused.serve import _plugin  # noqa: F401  (the plugin on the path)

from vllm_tt_plugin.hy4 import store as _store  # noqa: E402
from vllm_tt_plugin.hy4.store import Conversation, FramePool, Grant, PrefixIndex, Stats  # noqa: E402, F401

# the store's numbers are stated on both sides of the line: they are the same numbers
assert (_store.PERIOD, _store.FRAME_TOKENS, _store.TABLE_FRAMES, _store.UNMAPPED) == (
    PERIOD,
    FRAME_TOKENS,
    TABLE_FRAMES,
    UNMAPPED,
)
assert _store.FRAME_BANK_BYTES == max(Geometry.pool(kind).frame_base(1) for kind in KINDS)


class KvStore(_store.KvStore):
    """The plugin's store with the device's byte tables."""

    def pool_bytes_per_chip(self) -> int:
        return self.pool.num_frames * (self.frame_tokens // FRAME_TOKENS) * sum(k.frame_bytes_per_chip for k in KINDS)

    def tables(self) -> dict:
        """{"frames": per decode row its conversation's pool frames in order (an unbound row: none), "latent",
        "index": the two tables of frame-major pool tensors}. An engine whose pool tensors have another shape
        (``frames.Store``) makes its tables from "frames"."""
        out = super().tables()
        out.update({kind.name: self.table(Geometry.pool(kind)) for kind in (LATENT, INDEX)})
        return out

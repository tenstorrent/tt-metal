# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""ssport (12-02): the runner-side host store of handed-off rows (ttnn-free; remote_runtime.py uses it)."""

from __future__ import annotations

import torch

SOURCES = ((2, 2), (8, 2), (14, 2), (20, 1))  # (layer, compress ratio) of every entry / index-key owner


class RowStore:
    """Host LRU of handed-off entry / key rows in GRID-token blocks, keyed by the sha1 of the prompt prefix that ENDS the block (the KV
    of positions < b + GRID depends only on those tokens). A returning turn writes its stored blocks from here and fetches only the
    rest from the remote (the remote's own prefix cache makes that cheap: DS41F-0181, ~1.1 s for +1.5k at 132k vs ~5 s for the
    whole 410 MB prefix). Windows are never stored (they are taken at each hand-off's end E). SSPORT_STORE_GB = 0: off.
    """

    def __init__(self, grid: int, max_bytes: int):
        from collections import OrderedDict

        self.grid, self.max_bytes, self.bytes = int(grid), int(max_bytes), 0
        self.blocks = OrderedDict()  # key -> {f"ent{L}" / f"key{L}": tensor rows of the block}
        self.hits = self.misses = 0

    @staticmethod
    def _keys(tokens, upto: int, grid: int) -> list:
        import hashlib

        import numpy as np

        h, out = hashlib.sha1(), []
        a = np.asarray(tokens[:upto], dtype=np.int32)
        for b in range(0, upto - upto % grid, grid):
            h.update(a[b : b + grid].tobytes())
            out.append(h.hexdigest())
        return out

    def match(self, tokens, upto: int) -> tuple:
        """(B, blocks): the longest run of stored blocks from position 0 within [0, upto), B its end."""
        if self.max_bytes <= 0:
            return 0, []
        got = []
        for k in self._keys(tokens, upto, self.grid):
            v = self.blocks.get(k)
            if v is None:
                break
            self.blocks.move_to_end(k)
            got.append(v)
        self.hits += len(got)
        return len(got) * self.grid, got

    def put(self, tokens, lo: int, E: int, blob: dict) -> int:
        """store the whole blocks [b, b + grid) inside [lo, E) of ``blob`` (rows from lo); -> blocks stored."""
        if self.max_bytes <= 0:
            return 0
        keys, n = self._keys(tokens, E, self.grid), 0
        for i, k in enumerate(keys):
            b = i * self.grid
            if b < lo or k in self.blocks:
                continue
            v = {}
            for L, r in SOURCES:
                a0, a1 = (b - lo) // r, (b + self.grid - lo) // r
                v[f"ent{L}"] = blob[f"ent{L}"][a0:a1].clone()
                v[f"key{L}"] = blob[f"key{L}"][a0:a1].clone()
            size = sum(t.numel() * t.element_size() for t in v.values())
            self.blocks[k] = v
            self.bytes += size
            n += 1
        while self.bytes > self.max_bytes and self.blocks:
            _, v = self.blocks.popitem(last=False)
            self.bytes -= sum(t.numel() * t.element_size() for t in v.values())
        self.misses += n
        return n

    @staticmethod
    def concat(blocks: list, lo: int, hi: int) -> dict:
        out = {"lo": lo, "hi": hi}
        for L, _ in SOURCES:
            for t in ("ent", "key"):
                out[f"{t}{L}"] = torch.cat([v[f"{t}{L}"] for v in blocks]) if blocks else None
        return out

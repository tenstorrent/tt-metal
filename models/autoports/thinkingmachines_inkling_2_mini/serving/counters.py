# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Read sampling counts between local benchmark runs on the single TP4 worker."""

from mmap import mmap
from struct import Struct

_LAYOUT = Struct("<QQQQ")
_KEYS = ("host", "full", "filtered", "prefill_tokens")


class Counts:
    def __init__(self, path):
        with path.open("x+b") as f:
            f.truncate(_LAYOUT.size)
            self.data = mmap(f.fileno(), _LAYOUT.size)

    def record(self, steps, prefill_tokens):
        _LAYOUT.pack_into(self.data, 0, steps["host"], steps["full"], steps["filtered"], prefill_tokens)

    def close(self):
        self.data.close()


def read_counts(path):
    values = _LAYOUT.unpack(path.read_bytes()) if path.exists() else (0,) * len(_KEYS)
    return dict(zip(_KEYS, values))

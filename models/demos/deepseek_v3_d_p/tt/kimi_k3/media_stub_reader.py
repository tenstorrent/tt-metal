# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stand-in for the media embedding store on Kimi's first rank (``PREFILL_MEDIA_STUB_EMBEDDINGS=1``).

A stub key (``media.stub_keys.stub_media_key``) names its token count. The value is what the MoonViT-V2 encoder
service stores (``kimi_k3_moonvit_v2/service/format.py``): a 16-byte header, then ``n`` seeded bf16 rows of
width ``hidden``. Implements ``models/common/multimedia_store/reader.py``'s ``EmbeddingReader``.
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict

import torch

from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable
from models.demos.common.prefill.media.stub_keys import stub_key_tokens
from models.experimental.kimi_k3_moonvit_v2.service import format as media_format


class StubEmbeddingReader:
    """Values are kept, least recently used dropped first beyond ``max_bytes``.

    A view points into the cached buffer and stays valid until that key is evicted or ``close``.
    """

    def __init__(self, hidden: int, max_bytes: int = 1 << 30):
        self.hidden = hidden
        self.max_bytes = max_bytes
        self._values: OrderedDict[bytes, memoryview] = OrderedDict()
        self._bytes = 0
        self._closed = False

    def fetch(self, media_key: bytes) -> memoryview:
        (got,) = self.fetch_batch([FetchRequest(media_key)])
        if isinstance(got, Exception):
            raise got
        return got

    def fetch_batch(self, requests) -> list[memoryview | Exception]:
        self._check_open()
        out = []
        for media_key, offset, length in (FetchRequest(*r) for r in requests):
            try:
                value = self._value(media_key)
            except (Missing, ValueError) as e:
                out.append(e.with_traceback(None))
                continue
            out.append(value[offset:] if length == -1 else value[offset : offset + length])
        return out

    def size(self, media_key: bytes) -> int:
        """Bytes stored under ``media_key``."""
        self._check_open()
        return len(self._value(media_key))

    def close(self) -> None:
        self._closed = True
        self._values.clear()
        self._bytes = 0

    def _check_open(self) -> None:
        if self._closed:
            raise StoreUnavailable("stub reader is closed")

    def _value(self, media_key: bytes) -> memoryview:
        cached = self._values.get(media_key)
        if cached is not None:
            self._values.move_to_end(media_key)
            return cached
        try:
            n = stub_key_tokens(media_key)
        except (ValueError, struct.error) as e:
            raise Missing(media_key.hex()) from e
        if not n:
            raise ValueError(f"stub media key {media_key.hex()} has no tokens")
        raw = bytearray(media_format.stored_nbytes(n, self.hidden))
        buf = memoryview(raw)
        media_format.Header("image").write(buf)
        gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(media_key).digest()[:7], "little"))
        rows = (torch.randn(n, self.hidden, generator=gen) * 0.02).to(torch.bfloat16)
        media_format.embeddings(buf, self.hidden)[:] = rows.view(torch.int16).numpy()
        self._values[media_key] = buf
        self._bytes += len(buf)
        while self._bytes > self.max_bytes and len(self._values) > 1:
            self._bytes -= len(self._values.popitem(last=False)[1])
        return buf

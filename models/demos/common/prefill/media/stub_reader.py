# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stands in for the media embedding store. A stub key (``stub_keys.stub_media_key``) names its token count; its value
is laid out as the model's encoder stores it, a header then seeded bf16 rows. Implements
``models/common/multimedia_store/reader.py``'s ``EmbeddingReader``."""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from types import ModuleType

import torch

from models.common.multimedia_store.reader import FetchRequest, Missing, StoreUnavailable
from models.demos.common.prefill.media.stub_keys import stub_key_tokens, stub_token_grid


class StubEmbeddingReader:
    """``media_format`` is the model's stored-value module (``Header``, ``stored_nbytes``, ``embeddings``); ``kind``
    is the media kind every value's header names. With ``token_grid`` each header also records the image's grid
    (stub_token_grid), for a format whose Header takes one.

    Values are kept, least recently used dropped first beyond ``max_bytes``, so a repeated fetch costs a lookup rather
    than a fresh randn of the whole value. A view points into the cached buffer and stays valid until that key is
    evicted or ``close``.
    """

    def __init__(
        self,
        media_format: ModuleType,
        hidden: int,
        max_bytes: int = 1 << 30,
        kind: str = "image",
        token_grid: bool = False,
    ):
        self.media_format = media_format
        self.kind = kind
        self.token_grid = token_grid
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
        self._check_open()
        return self.media_format.stored_nbytes(self._tokens(media_key), self.hidden)

    def close(self) -> None:
        self._values.clear()
        self._bytes = 0
        self._closed = True

    def _check_open(self) -> None:
        if self._closed:
            raise StoreUnavailable("the stub reader is closed")

    def _tokens(self, media_key: bytes) -> int:
        try:
            n = stub_key_tokens(media_key)
        except (ValueError, struct.error) as e:
            raise Missing(media_key.hex()) from e
        if not n:
            raise ValueError(f"stub media key {media_key.hex()} has no tokens")
        return n

    def _value(self, media_key: bytes) -> memoryview:
        cached = self._values.get(media_key)
        if cached is not None:
            self._values.move_to_end(media_key)
            return cached
        fmt, n = self.media_format, self._tokens(media_key)
        buf = memoryview(bytearray(fmt.stored_nbytes(n, self.hidden)))
        (fmt.Header(self.kind, stub_token_grid(n)) if self.token_grid else fmt.Header(self.kind)).write(buf)
        rows = fmt.embeddings(buf, self.hidden)
        gen = torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(media_key).digest()[:7], "little"))
        rows[:] = (torch.randn(rows.shape, generator=gen) * 0.02).to(torch.bfloat16).view(torch.int16).numpy()
        self._values[media_key] = buf
        self._bytes += len(buf)
        while self._bytes > self.max_bytes and len(self._values) > 1:
            self._bytes -= len(self._values.popitem(last=False)[1])
        return buf

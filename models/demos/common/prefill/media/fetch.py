# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Read a forward's stored media and fail only the chunks whose media can't be served."""

from __future__ import annotations

from collections import Counter
from types import ModuleType
from typing import Callable

import numpy as np
from loguru import logger

from models.common.multimedia_store.reader import FetchRequest, StoreUnavailable


def image_rows(media_format: ModuleType, hidden: int) -> Callable:
    """``decode`` for fetch_media: a stored value's image rows, read with the model's ``media_format`` module."""

    def decode(key: bytes, buf) -> np.ndarray:
        kind = media_format.Header.read(buf).kind
        if kind != "image":
            raise ValueError(f"media key {key.hex()} holds {kind!r}, not image rows")
        return media_format.embeddings(buf, hidden)

    return decode


def media_rows(media_format: ModuleType, hidden: int) -> Callable:
    """``decode`` for fetch_media: a stored value's rows, an image's or a video segment's (they share the row format),
    read with the model's ``media_format`` module, whose ``Header.read`` refuses any other kind."""

    def decode(key: bytes, buf) -> np.ndarray:
        media_format.Header.read(buf)
        return media_format.embeddings(buf, hidden)

    return decode


def _decoded(decode, key: bytes, buf):
    try:
        return decode(key, buf)
    except ValueError as e:
        return e.with_traceback(None)  # kept past this call: drop the frames


def fetch_media(reader, refs, decode, sink=None, failures: Counter | None = None) -> tuple[list, Callable, dict]:
    """The refs to splice, ``rows_of(ref)`` for ``plan_media_splice`` and the failed chunks.

    One ``fetch_batch`` for the forward's keys. ``decode(key, buf)`` gives a stored value's rows and raises ValueError
    for a value it can't splice. ``rows_of`` returns what ``decode`` did: a view into the reader's buffer is valid only
    until the next fetch. Every ref's token count is checked against its value before any device work.

    A chunk with a ref that can't be served (the reader's error for its key, a value ``decode`` refuses, or a token
    count other than the ref's) fails its request alone: its refs are left out, so its image positions keep their token
    embeddings, and it comes back in the failed chunks, by chunk index with its first error, for report_failed. Without
    a sink the first such error is raised. ``failures`` counts fetches that failed as a whole as batch_failed.
    """
    failures = Counter() if failures is None else failures
    keys = list(dict.fromkeys(ref.media_key for ref in refs))
    try:
        bufs = reader.fetch_batch([FetchRequest(key) for key in keys])
    except StoreUnavailable as e:
        failures["batch_failed"] += 1
        got = dict.fromkeys(keys, StoreUnavailable(str(e)))  # kept past this call: a copy without frames
    else:
        got = {k: b if isinstance(b, Exception) else _decoded(decode, k, b) for k, b in zip(keys, bufs, strict=True)}
    failed = {}
    for ref in refs:
        rows = got[ref.media_key]
        if isinstance(rows, Exception):
            failed.setdefault(ref.chunk_index, rows)
        elif len(rows) != ref.num_tokens:
            failed.setdefault(
                ref.chunk_index,
                ValueError(f"{ref}: stored value has {len(rows)} tokens, the ref names {ref.num_tokens}"),
            )
    if failed and sink is None:
        raise next(iter(failed.values()))
    return [ref for ref in refs if ref.chunk_index not in failed], lambda ref: got[ref.media_key], failed


def report_failed(chunks, failed: dict, sink, failures: Counter) -> None:
    """Report each chunk fetch_media failed through ``sink.chunk_failed``, once the other chunks' rows are staged, and
    count it in ``failures`` by its error's class."""
    for k, e in failed.items():
        c = chunks[k]
        failures[type(e).__name__] += 1
        logger.error(
            f"prefill: failing slot {c.slot_id} chunk [{c.actual_start}, {c.actual_end}): {e!r}; "
            f"media failures so far: {dict(failures)}"
        )
        sink.chunk_failed(c.slot_id, c.actual_start, c.actual_end)

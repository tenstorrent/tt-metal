# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which of a forward's media refs can be spliced.

One fetch, then per chunk: a key the store cannot serve, or a value whose row count is not the ref's, fails
that chunk's request and no other. With no sink the first such error is raised (a caller that never opted in
keeps failing the forward). With a sink, those chunks' refs are dropped and ``report()`` calls
``sink.chunk_failed`` after the caller has copied the rows it is keeping, so a full ring cannot hold the
store's lease on the fetched values.

MiniMax-M3 (#68216) and Kimi both use this. There is no second failure path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from loguru import logger

from models.common.multimedia_store.reader import FetchRequest, StoreUnavailable
from models.demos.common.prefill.prefill_chunk import MediaRef, PrefillChunk


def fetch_media_values(reader, keys: Sequence[bytes], decode: Callable, failures: Counter) -> dict[bytes, object]:
    """One ``fetch_batch``. Each key maps to decoded rows, or the error that keeps it from being spliced.

    ``decode(key, buf)`` returns the rows or raises ``ValueError`` (a value that is not image rows). An error
    that fails the whole fetch is every key's, and counts once in ``failures["batch_failed"]``. A per-key
    error returned in the batch is kept as that key's value.
    """
    try:
        got = reader.fetch_batch([FetchRequest(key) for key in keys])
    except StoreUnavailable as e:
        failures["batch_failed"] += 1
        # Kept past this call: a copy without the fetch's frames.
        return dict.fromkeys(keys, StoreUnavailable(str(e)))
    out = {}
    for key, buf in zip(keys, got, strict=True):
        if isinstance(buf, Exception):
            out[key] = buf
            continue
        try:
            out[key] = decode(key, buf)
        except ValueError as e:
            out[key] = e.with_traceback(None)
    return out


@dataclass
class ServedRefs:
    """Refs whose chunks can be spliced, and the failures to report once their rows have been copied."""

    refs: list
    rows_of: Callable
    _failed: list  # (chunk, error), in the order the refs named the chunks
    _sink: object
    _failures: Counter

    def report(self) -> None:
        """``chunk_failed`` for each failed chunk. Call after the kept rows are copied out of the fetch."""
        for chunk, err in self._failed:
            self._failures[type(err).__name__] += 1
            logger.error(
                f"prefill: failing slot {chunk.slot_id} chunk [{chunk.actual_start}, {chunk.actual_end}): {err!r}; "
                f"media failures so far: {dict(self._failures)}"
            )
            self._sink.chunk_failed(chunk.slot_id, chunk.actual_start, chunk.actual_end)


def serve_media_refs(
    refs: Sequence[MediaRef],
    chunks: Sequence[PrefillChunk],
    got: dict[bytes, object],
    *,
    sink,
    failures: Counter,
) -> ServedRefs:
    """Drop every ref of a chunk whose media cannot be served.

    ``got`` is ``fetch_media_values``' map. A value whose row count is not the ref's fails that chunk too.
    With ``sink`` None the first such error is raised and nothing is dropped. ``report()`` is separate so
    the caller can copy the kept rows first.
    """
    failed: dict[int, Exception] = {}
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
    kept = [ref for ref in refs if ref.chunk_index not in failed]
    reported = [(chunks[index], err) for index, err in failed.items()]
    return ServedRefs(kept, lambda ref: got[ref.media_key], reported, sink, failures)

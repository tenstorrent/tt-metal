# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: host PLE rows for a whole prompt chunk (numpy only, no ttnn): multi-thread n-gram hash + table gather, overlapped with the device.

The decode path hashes one token per lane per step (``ple_host.PleHostLookup``).  Prefill needs ``n`` chained tokens of ONE user per
chunk (16 table rows per token, 19-28 us/token/thread single-thread = a 35-52K tok/s cap).  The hash of token t depends only on the
raw tokens t-1 .. t-k (k = ngram_size - 1 = 2, with the EOS rule), so a chunk splits into independent slices that start from the
right history tail; ``os.preadv`` releases the GIL, so a thread pool scales the gather.  ``RowsPrefetch`` runs the NEXT chunk's
lookup while the device runs the current one.  Measured on the real 41 GB table (b6/c3/ple_rows.jsonl, 2048 random tokens, warm page
cache): ``pread`` mode 11-12 us/token and it ANTI-scales with threads (GIL + per-row syscalls: 41 us/token at 8); ``mmap`` mode 10.5 us/token
cold mappings, 2.6 at 4 threads, 1.8 at 8 (one numpy fancy gather per file, no GIL-held loop) -> open the prefill table with ``mode="mmap"``.
Output = int16 bf16-bits ``[n, 2048]`` (the decode ``staging`` row format).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable, ngram_ids

MIN_SLICE = 64  # tokens per thread slice (below this the pool overhead dominates)


def initial_tail(table: PleTable) -> np.ndarray:
    """History of a fresh user: k EOS tokens (the reference cache's left pad)."""
    return np.full(len(table.multipliers) - 1, table.eos, dtype=np.int64)


def next_tail(tail: np.ndarray, tokens: np.ndarray) -> np.ndarray:
    """History after consuming ``tokens`` (the last k raw tokens, left-padded with the old tail)."""
    return np.concatenate([tail, np.asarray(tokens, dtype=np.int64)])[-len(tail) :].copy()


def _slice_rows(table: PleTable, full: np.ndarray, k: int, a: int, b: int, out: np.ndarray) -> None:
    ids, _ = ngram_ids(
        full[None, a + k : b + k],
        full[None, a : a + k],
        table.eos,
        table.multipliers,
        table.head_vocab_sizes,
        table.head_offsets,
    )
    table.advise_rows(
        ids
    )  # mmap mode: WILLNEED the slice's rows so its faults are one parallel read, not N serial ones
    table.gather(ids.reshape(-1), out[a:b].reshape(-1, table.width))


def lookup_rows(
    table: PleTable,
    tokens: np.ndarray,
    tail: np.ndarray,
    pool: ThreadPoolExecutor | None = None,
    threads: int = 8,
    out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rows for ``tokens`` (int64 ``[n]``, one user's next prompt tokens) after history ``tail`` ``[k]``: (int16 ``[n, heads*width]``,
    the history after them).  Bit-identical to ``PleTable.lookup_tokens_lanes(tokens[None], tail[None])`` for any ``threads``.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    if tokens.size and (tokens.min() < 0 or tokens.max() >= table.cfg.vocab_size):
        raise ValueError(f"PLE tokens must be in [0, {table.cfg.vocab_size})")
    n, k = tokens.size, tail.size
    heads = len(table.head_vocab_sizes)
    out = np.empty((n, heads * table.width), dtype=np.int16) if out is None else out
    full = np.concatenate([tail, tokens])
    cuts = np.linspace(0, n, max(1, min(threads, n // MIN_SLICE)) + 1).astype(int)
    spans = [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    if len(spans) <= 1 or pool is None:
        for a, b in spans:
            _slice_rows(table, full, k, a, b, out)
    else:
        for f in [pool.submit(_slice_rows, table, full, k, a, b, out) for a, b in spans]:
            f.result()
    return out, full[-k:].copy()


def _slice_job(span: Future, tokens: np.ndarray, tail: np.ndarray, off: int) -> tuple[np.ndarray, np.ndarray]:
    """D-798: one chunk's slice of an admitted span (``PleRowsAdapter.prefetch``): the span's lookup is already running, this waits for it."""
    rows, _ = span.result()
    return rows[off : off + tokens.size], next_tail(tail, tokens)


class RowsPrefetch:
    """Chunk-ahead lookup: ``submit(tokens, tail) -> Future[(rows, tail_after)]`` runs on a background thread that fans out to ``threads``
    slice workers.  The caller submits chunk c+1 before running chunk c on the device and ``result()``s it afterwards.
    """

    def __init__(self, table: PleTable, threads: int = 8):
        self.table, self.threads = table, threads
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ple-rows")
        self.driver = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ple-chunk"
        )  # separate: slice jobs never wait on a busy pool

    def _job(self, tokens, tail):
        res = lookup_rows(self.table, tokens, tail, self.pool, self.threads)
        self.table.release_mappings()  # mmap mode: a chunk touches ~16 folios per token; drop the mappings (the page cache keeps the data)
        return res

    def submit(self, tokens: np.ndarray, tail: np.ndarray) -> Future:
        return self.driver.submit(self._job, tokens, tail)

    def submit_slice(self, span: Future, tokens: np.ndarray, tail: np.ndarray, off: int) -> Future:
        """``submit`` for a chunk whose rows are ``off`` rows into an already submitted span (same driver thread: the slice runs after the span)."""
        return self.driver.submit(_slice_job, span, np.asarray(tokens), np.asarray(tail), int(off))

    def close(self) -> None:
        self.driver.shutdown(wait=True)
        self.pool.shutdown(wait=True)

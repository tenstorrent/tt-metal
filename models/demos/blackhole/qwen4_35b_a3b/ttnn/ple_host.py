# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 PLE host path: n-gram hash of the 32 decode lanes + gather of the 41 GB table into a [lanes, 2048] bf16 row block.

CPU only (numpy + torch, no ttnn, no device). Builds on ``tt/ple.py`` (``HostPLEEmbedding``: config-derived hash spec already
cross-checked against the three stored I64 tensors) and ``checkpoint.py``; adds the decode-step form ported from qwen38_flash_next
``ttnn/ple.py`` (``ngram_token_ids_decode_step``, ``Qwen38ResidentPLELookup``, ``lookup_tokens_lanes``) and the lane fast path of
PR #67897 (eae99625a20: numpy lane hash, mmap gather, persistent payload), every dimension from ``Qwen4Config``:

* hash (HF ``Qwen4MoeTextNGramEmbedding``): ``mixed_n = XOR_{p<n} shift_p(t) * m_p`` (int64), ``id[h] = mixed_n % P_h + off_h``; bigram
  heads first, then trigram heads; ``shift_p(t)`` is the token p back unless an EOS lies in ``hist[t-p .. t-1]`` (then EOS).
  Every product is < 2**63 (multipliers are bounded by ``(2**63-1) / vocab``), so int64 numpy equals the reference bit for bit.
* the table is ``ngram_shards`` checkpoint tensors ``[rows_per_shard, head_dim]`` in a few safetensors files. Two gathers write the
  rows straight into the persistent staging tensor (no copy before the host-to-device write):
  ``pread`` (default): one ``preadv`` per row, no mapping, process RSS stays flat (~0.3-0.4 ms for 32 lanes x 16 rows, warm; ``advise`` (default True)
  queues every row with WILLNEED first: +0.08 ms warm, but ~1.1 ms instead of ~25 ms per step when the table is not in the page cache);
  ``mmap``: each file mapped once and viewed through a stride-2 element window, ONE numpy fancy-index gather per touched file
  (~0.1 ms warm) but on this kernel every first touch of a row maps its whole 2 MB page-cache folio into the process, so RSS
  (shared file pages, not extra memory) climbs ~1 GB per step toward the table size; ``release_mappings`` /
  ``PleHostLookup(release_every=N)`` drop the mappings again (the page cache keeps the data) at a cost, see RESULT.md.
* page cache: a cold row is a disk read (~50-100 us), so the table should be resident before decode (``prewarm``:
  posix_fadvise WILLNEED, no copy, no RSS); ``PleTable.cold_rows`` counts the misses a run took.
"""

from __future__ import annotations

import logging
import mmap
import os
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from numpy.lib.stride_tricks import as_strided

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tt.ple import HostPLEEmbedding

logger = logging.getLogger(__name__)


def ngram_token_ids_decode_step(
    token_id: int, context: Sequence[int] | None, *, eos_token_id: int, multipliers, head_vocab_sizes, head_offsets
) -> tuple[list[int], tuple[int, ...]]:
    """One lane, one token, plain python ints: the head ids (bigram heads first) and the next raw context.
    ``context`` is the raw history of the last ``ngram_size - 1`` tokens; ``None`` is a fresh history of EOS."""
    k = len(multipliers) - 1
    heads_per_ngram = len(head_vocab_sizes) // k
    history = [eos_token_id] * k if context is None else list(context)
    shifted = [token_id] + [eos_token_id if eos_token_id in history[-s:] else history[-s] for s in range(1, k + 1)]
    ids = []
    for ngram in range(2, k + 2):
        mixed = 0
        for position in range(ngram):
            mixed ^= shifted[position] * multipliers[position]
        for head in range((ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram):
            ids.append(mixed % head_vocab_sizes[head] + head_offsets[head])
    return ids, tuple(history[1:]) + (token_id,)


def ngram_ids(tokens: np.ndarray, contexts: np.ndarray, eos_token_id: int, multipliers, head_vocab_sizes, head_offsets):
    """Vectorised hash: ``tokens`` int64 ``[lanes, R]`` (R chained tokens per lane), ``contexts`` int64 ``[lanes, k]`` raw history.
    Returns (ids ``[lanes, R, heads]``, history ``[lanes, k + R]``); lane u's context after r tokens is ``history[u, r:r+k]``.
    """
    lanes, steps = tokens.shape
    k = len(multipliers) - 1
    heads_per_ngram = len(head_vocab_sizes) // k
    history = np.concatenate([contexts, tokens], axis=1)
    eos_before = np.zeros((lanes, k + steps + 1), dtype=np.int64)  # eos_before[:, j] = EOS count in history[:, :j]
    np.cumsum(history == eos_token_id, axis=1, out=eos_before[:, 1:])
    at = np.arange(k, k + steps)
    shifted = [tokens] + [
        np.where(eos_before[:, at] - eos_before[:, at - s] == 0, history[:, at - s], eos_token_id) for s in range(1, k + 1)
    ]  # fmt: skip
    sizes, offsets = np.asarray(head_vocab_sizes, dtype=np.int64), np.asarray(head_offsets, dtype=np.int64)
    blocks = []
    for ngram in range(2, k + 2):
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = mixed ^ (shifted[position] * multipliers[position])
        heads = slice((ngram - 2) * heads_per_ngram, (ngram - 1) * heads_per_ngram)
        blocks.append(mixed[..., None] % sizes[heads] + offsets[heads])
    return np.concatenate(blocks, axis=-1), history


def pread_rows(
    fds: Sequence[int], offsets: Sequence[int], view: memoryview, row_bytes: int, advise: bool = False
) -> None:
    """``view[i*row_bytes : (i+1)*row_bytes] = file fds[i] at offsets[i]`` for every i, one ``preadv`` per row. ``advise``: first
    queue every row with ``posix_fadvise(WILLNEED)`` so N page-cache misses are one parallel disk round trip (~1 ms for 512 rows
    on this NVMe) instead of N sequential ones (~26 ms); it costs ~0.15 ms when everything is already cached."""
    if advise:
        for fd, offset in zip(fds, offsets):
            os.posix_fadvise(fd, offset, row_bytes, os.POSIX_FADV_WILLNEED)
    for i, (fd, offset) in enumerate(zip(fds, offsets)):
        if os.preadv(fd, (view[i * row_bytes : (i + 1) * row_bytes],), offset) != row_bytes:
            raise ValueError(f"truncated PLE table row at byte offset {offset}")


class PleTable:
    """The n-gram table of the PLE layer: ``HostPLEEmbedding`` (hash spec) + validated geometry + row gather (``mode``)."""

    def __init__(self, embedding: HostPLEEmbedding, mode: str = "pread", advise: bool = True):
        ckpt, cfg = embedding.source, embedding.cfg
        if not isinstance(ckpt, Qwen4Checkpoint):
            raise TypeError("PleTable needs a HostPLEEmbedding over a Qwen4Checkpoint (it reads the shard files)")
        if mode not in ("pread", "mmap"):
            raise ValueError(f"PLE gather mode must be 'pread' or 'mmap', got {mode!r}")
        self.embedding, self.cfg, self.mode, self.advise = (
            embedding,
            cfg,
            mode,
            advise,
        )  # advise: WILLNEED every row first (cold table)
        self.rows_per_shard, self.width = embedding.rows_per_shard, cfg.ple_head_dim
        spec = embedding.spec
        self.eos, self.multipliers = cfg.eos_token_id, tuple(int(v) for v in spec.layer_multipliers)
        self.head_vocab_sizes = tuple(int(v) for v in spec.head_vocab_sizes)
        self.head_offsets = tuple(int(v) for v in spec.head_offsets)
        if (cfg.vocab_size - 1) * max(self.multipliers) >= 1 << 63:
            raise ValueError("PLE hash multipliers would overflow int64 for this vocabulary")
        self._files: dict[str, tuple[int, int, int]] = {}  # shard file -> (fd, size, data start)
        file_of, byte_base = [], []
        for name in embedding.table_names:
            meta = ckpt.metadata(name)
            if meta.dtype != "BF16" or meta.shape != (self.rows_per_shard, self.width):
                raise ValueError(
                    f"PLE table part {name} is {meta.dtype}{meta.shape}, expected BF16 {(self.rows_per_shard, self.width)}"
                )
            if meta.shard not in self._files:
                fd = os.open((ckpt.root / meta.shard).resolve(strict=True), os.O_RDONLY | os.O_CLOEXEC)
                self._files[meta.shard] = (fd, os.fstat(fd).st_size, 8 + int.from_bytes(os.pread(fd, 8, 0), "little"))
            file_of.append(list(self._files).index(meta.shard))
            byte_base.append(self._files[meta.shard][2] + meta.data_offsets[0])
        if any(b % 2 for b in byte_base):
            raise ValueError("odd byte offset in the table, cannot view BF16 as 16-bit elements")
        self._file_of, self._byte_base = np.array(file_of, dtype=np.int64), np.array(byte_base, dtype=np.int64)
        self._fd_of = np.array([f[0] for f in self._files.values()], dtype=np.int64)[self._file_of]
        self._anon: np.ndarray | None = None  # pin(): resident anonymous copy of every part, int16 [parts * rows_per_shard, width] (row = global id)
        self._maps: list[mmap.mmap] = []
        self._windows = []  # mmap mode, per file: row i of the window = the 16-bit elements [i, i + width)
        if mode == "mmap":
            for fd, size, _ in self._files.values():
                self._maps.append(mmap.mmap(fd, 0, prot=mmap.PROT_READ))
                flat = np.frombuffer(self._maps[-1], dtype=np.int16, count=size // 2)
                self._windows.append(
                    as_strided(flat, shape=(flat.size - self.width + 1, self.width), strides=(2, 2), writeable=False)
                )

    @classmethod
    def open(cls, snapshot: str | Path, mode: str = "pread", advise: bool = True) -> "PleTable":
        checkpoint = Qwen4Checkpoint(snapshot)
        return cls(HostPLEEmbedding(checkpoint, checkpoint.config), mode, advise)

    def advise_rows(self, ids: np.ndarray) -> None:
        """mmap mode, cold table: queue every row with ``posix_fadvise(WILLNEED)`` BEFORE the mapping is touched, so the N
        page faults of the gather are one parallel disk round trip instead of N serial ones (a cold fault through the
        mapping is a ~0.3-0.4 ms disk read per row: 3.6 s for a 1610-token prefill chunk, against 71 ms advised).  ~0.3 us
        per row when the folios are already cached, so a warm chunk pays ~1 ms for the 4096-row batch."""
        if self.mode != "mmap" or not self.advise:
            return
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        shard, local = np.divmod(ids, self.rows_per_shard)
        row_bytes = self.width * 2
        offsets = (self._byte_base[shard] + local * row_bytes).tolist()
        for fd, offset in zip(self._fd_of[shard].tolist(), offsets):
            os.posix_fadvise(fd, offset, row_bytes, os.POSIX_FADV_WILLNEED)

    def gather(self, ids: np.ndarray, out: np.ndarray) -> None:
        """Rows ``ids`` (int64 ``[N]``, request order) into ``out`` (C-contiguous int16 ``[N, width]``)."""
        shard, local = np.divmod(ids, self.rows_per_shard)
        if self._anon is not None:
            out[:] = self._anon[ids]
            return
        if self.mode == "pread":
            row_bytes = self.width * 2
            offsets = (self._byte_base[shard] + local * row_bytes).tolist()
            pread_rows(
                self._fd_of[shard].tolist(), offsets, memoryview(out.reshape(-1).view(np.uint8)), row_bytes, self.advise
            )
            return
        elem = self._byte_base[shard] // 2 + local * self.width
        file_of = self._file_of[shard]
        for f in range(len(self._windows)):
            sel = np.flatnonzero(file_of == f)
            if sel.size:
                out[sel] = self._windows[f][elem[sel]]

    def pin(self, min_free_gb: float = 12.0, chunk: int = 256 << 20) -> dict:
        """Copy the whole table into resident anonymous memory (QWEN4_PLE_HOST_PIN): a gather never touches the page cache or the disk again,
        however much other jobs evict.  Each chunk is read straight into the final array and its page-cache copy dropped (FADV_DONTNEED),
        so host RAM peaks at about the table size, not twice.  Refuses (returns ``pinned=False``, table unchanged) when MemAvailable minus
        the table would fall below ``min_free_gb``.  Also ``mlock``s as much as RLIMIT_MEMLOCK allows (best effort: keeps it out of swap).
        Returns ``{"pinned", "gb", "secs", "mlocked_gb", "memavail_gb"}``."""
        import ctypes
        import resource

        t0 = time.perf_counter()
        part_bytes = self.rows_per_shard * self.width * 2
        need = part_bytes * len(self._byte_base)
        avail = 0
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
        info = {"pinned": False, "gb": round(need / 1e9, 2), "memavail_gb": round(avail / 1e9, 1)}
        if self._anon is not None:
            return {**info, "pinned": True, "secs": 0.0}
        if avail - need < min_free_gb * 1e9:
            logger.warning(
                "PLE pin refused: table %.1f GB, MemAvailable %.1f GB, want %.0f GB free after",
                need / 1e9,
                avail / 1e9,
                min_free_gb,
            )
            return info
        big = np.empty((len(self._byte_base) * self.rows_per_shard, self.width), dtype=np.int16)
        flat = memoryview(big.reshape(-1).view(np.uint8))
        for i in range(len(self._byte_base)):
            fd, start = int(self._fd_of[i]), int(self._byte_base[i])
            for off in range(0, part_bytes, chunk):
                n = min(chunk, part_bytes - off)
                if os.preadv(fd, (flat[i * part_bytes + off : i * part_bytes + off + n],), start + off) != n:
                    raise ValueError(f"truncated PLE table part {i} at byte {start + off}")
                os.posix_fadvise(fd, start + off, n, os.POSIX_FADV_DONTNEED)
        soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        want = need if soft == resource.RLIM_INFINITY else min(need, soft)
        locked = (
            want
            if ctypes.CDLL(None, use_errno=True).mlock(ctypes.c_void_p(big.ctypes.data), ctypes.c_size_t(want)) == 0
            else 0
        )
        self._anon = big
        return {
            **info,
            "pinned": True,
            "secs": round(time.perf_counter() - t0, 1),
            "mlocked_gb": round(locked / 1e9, 2),
        }

    def release_mappings(self) -> None:
        """mmap mode: drop this process's page-table entries of the table (the page cache keeps the data): bounds RSS."""
        for mm in self._maps:
            mm.madvise(mmap.MADV_DONTNEED)

    def prewarm(self) -> None:
        """Queue the whole table into the page cache (asynchronous readahead; no copy, no RSS)."""
        for fd, _, _ in self._files.values():
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)

    def _page_scan(self, advise: bool = False, runs: list | None = None) -> tuple[int, int]:
        """``(pages, resident)`` of the table's byte ranges in the page cache (``mincore`` over a temporary mapping of every table part; nothing is touched).
        ``advise``: queue WILLNEED for the missing runs (neighbouring runs closer than 16 pages are merged: the gap is cheaper than a second request).
        ``runs``: a list that receives ``(fd, file offset, bytes)`` of every merged missing run (``warm``'s blocking read).
        """
        import ctypes

        libc, page = ctypes.CDLL(None, use_errno=True), mmap.PAGESIZE
        pages = resident = 0
        for i in range(len(self._byte_base)):
            fd, start, nbytes = int(self._fd_of[i]), int(self._byte_base[i]), self.rows_per_shard * self.width * 2
            lo = start // page * page
            length = start + nbytes - lo
            mm = mmap.mmap(fd, length, offset=lo, prot=mmap.PROT_READ)
            view = np.frombuffer(mm, dtype=np.uint8)
            vec = np.zeros(-(-length // page), dtype=np.uint8)
            rc = libc.mincore(
                ctypes.c_void_p(view.ctypes.data), ctypes.c_size_t(length), ctypes.c_void_p(vec.ctypes.data)
            )
            err = ctypes.get_errno()
            del view
            mm.close()
            if rc != 0:
                raise OSError(err, "mincore failed on a PLE table part")
            pages += vec.size
            hit = (vec & 1).astype(bool)
            resident += int(hit.sum())
            if (advise or runs is not None) and not hit.all():
                miss = np.flatnonzero(~hit)
                cut = (
                    np.flatnonzero(np.diff(miss) > 16) + 1
                )  # runs of missing pages separated by < 16 resident ones are one request
                for run in np.split(miss, cut):
                    off, nbytes = lo + int(run[0]) * page, (int(run[-1]) - int(run[0]) + 1) * page
                    if advise:
                        os.posix_fadvise(fd, off, nbytes, os.POSIX_FADV_WILLNEED)
                    if runs is not None:
                        runs.append((fd, off, nbytes))
        return pages, resident

    def resident_fraction(self) -> float:
        """Fraction of the table's pages that are in the page cache right now (a cold page costs a serial ~0.04-0.4 ms disk read per mmap fault)."""
        pages, resident = self._page_scan()
        return resident / max(pages, 1)

    READ_CHUNK = 64 << 20  # warm()'s blocking fallback reads the missing runs in chunks of this many bytes

    def _read_runs(self, runs: list, deadline: float) -> int:
        """Blocking sequential ``preadv`` of every ``(fd, offset, bytes)`` run into a scratch buffer (the read puts the pages into the page cache); stops at ``deadline`` (perf_counter).  Returns the bytes read."""
        buf = memoryview(bytearray(min(self.READ_CHUNK, max((n for _, _, n in runs), default=1))))
        total = 0
        for fd, off, nbytes in runs:
            while nbytes > 0 and time.perf_counter() < deadline:
                got = os.preadv(fd, [buf[: min(nbytes, len(buf))]], off)
                if got <= 0:  # past the end of the file: nothing more to read here
                    break
                off, nbytes, total = off + got, nbytes - got, total + got
        return total

    def warm(self, timeout_s: float = 300.0, poll_s: float = 0.5, stall_s: float = 30.0) -> dict:
        """Make every page of the table resident: a decode round then never waits for the disk (the B = 4 / 8 ring rounds of WP4 / WP5 gather 128 / 256 rows per round; a 5 % cold table
        costs ~2 ms per round with ``mmap``, ~0.4 ms with ``pread`` + advise).  Every poll re-issues WILLNEED for the missing runs (under memory pressure the kernel declines or drops the
        readahead: asked once it never finishes, D-179); after ``stall_s`` without progress the missing runs are read with blocking sequential ``preadv`` (``READ_CHUNK`` at a time) until
        every page is resident or ``timeout_s`` is over.  Returns ``{"before", "after", "secs", "pread_bytes", "pread_passes"}``: ``after`` is the last measured residency (a timeout is not
        an error, the gather still works, it only may wait; the caller decides what residency it accepts and says so).
        """
        t0 = time.perf_counter()
        pages, resident = self._page_scan(advise=True)
        before = resident / max(pages, 1)
        last = best_t = t0
        best, pread_bytes, passes = resident, 0, 0
        while resident < pages and time.perf_counter() - t0 < timeout_s:
            time.sleep(poll_s)
            if (
                time.perf_counter() - best_t >= stall_s
            ):  # no page became resident for stall_s: the asynchronous request is not being served
                runs: list = []
                self._page_scan(runs=runs)
                logger.warning(
                    "PLE table warm: no progress for %.0f s at %.4f resident, blocking read of %d missing runs (%.0f MB)",
                    stall_s, resident / max(pages, 1), len(runs), sum(n for _, _, n in runs) / 1e6,
                )  # fmt: skip
                pread_bytes += self._read_runs(runs, t0 + timeout_s)
                passes += 1
                best_t = time.perf_counter()
            pages, resident = self._page_scan(advise=True)
            if resident > best:
                best, best_t = resident, time.perf_counter()
            if (
                time.perf_counter() - last >= 10
            ):  # a cold table (evicted by other jobs) makes this loop run for minutes: say so
                last = time.perf_counter()
                logger.warning(
                    "PLE table warm: %.1f %% resident after %.0f s", 100 * resident / max(pages, 1), last - t0
                )
        return {
            "before": round(before, 4),
            "after": round(resident / max(pages, 1), 4),
            "secs": round(time.perf_counter() - t0, 2),
            "pread_bytes": pread_bytes,
            "pread_passes": passes,
        }

    def lookup_tokens_lanes(self, tokens: np.ndarray, contexts: np.ndarray, out: np.ndarray | None = None):
        """``tokens`` ``[lanes, R]`` chained from ``contexts`` ``[lanes, k]``: rows int16 ``[lanes, R, heads * head_dim]``
        (bf16 bits, bigram heads then trigram heads, lane-major) and the lanes' contexts after every token
        ``[lanes, R + 1, k]``. Nothing is mutated."""
        ids, history = ngram_ids(tokens, contexts, self.eos, self.multipliers, self.head_vocab_sizes, self.head_offsets)
        lanes, steps, heads = ids.shape
        rows = np.empty((lanes, steps, heads * self.width), dtype=np.int16) if out is None else out
        self.gather(ids.reshape(-1), rows.reshape(lanes * steps * heads, self.width))
        k = history.shape[1] - steps
        return rows, np.stack([history[:, r : r + k] for r in range(steps + 1)], axis=1)


class PleHostLookup:
    """Per-step host PLE input for up to ``lanes`` users: one token per lane in, the persistent ``[lanes, 2048]`` bf16
    ``staging`` block out (lane u = row u: its 16 hashed rows concatenated; rows of lanes without a token are zero).
    The lane contexts (last ``ngram_size - 1`` raw tokens) advance in ``step``."""

    def __init__(self, table: PleTable, lanes: int = 32, release_every: int = 0):
        self.table, self.lanes, self.release_every, self.steps = table, lanes, release_every, 0
        cfg = table.cfg
        self.staging = torch.zeros(
            lanes, cfg.ple_embedding_width, dtype=torch.bfloat16
        )  # H2D source; the address is stable
        self.contexts = np.full((lanes, cfg.ngram_size - 1), cfg.eos_token_id, dtype=np.int64)

    def reset(self, lane: int | None = None, prompt_tail: Sequence[int] = ()) -> None:
        """Fresh history (EOS) for ``lane`` (all lanes if None); ``prompt_tail`` = the last prompt tokens already consumed by
        prefill (only the last ``ngram_size - 1`` count, left-padded with EOS like the reference cache)."""
        k = self.contexts.shape[1]
        tail = [self.table.eos] * k + [int(t) for t in prompt_tail]
        self._check(np.asarray(tail, dtype=np.int64))
        for u in range(self.lanes) if lane is None else [lane]:
            self.contexts[u] = tail[-k:]

    def _check(self, tokens: np.ndarray) -> None:
        if tokens.size and (tokens.min() < 0 or tokens.max() >= self.table.cfg.vocab_size):
            raise ValueError(f"PLE tokens must be in [0, {self.table.cfg.vocab_size})")

    def step(self, tokens: Sequence[int], out: torch.Tensor | None = None) -> torch.Tensor:
        """Hash + gather one token per lane (``tokens[u]`` is lane u's new token, ``len(tokens) <= lanes``) into ``out``
        (default: the persistent staging) and advance those lanes' contexts. Returns the ``[lanes, 2048]`` bf16 block.
        """
        n = len(tokens)
        if not 0 < n <= self.lanes:
            raise ValueError(f"PLE step needs 1..{self.lanes} tokens, got {n}")
        x = np.asarray(tokens, dtype=np.int64).reshape(n, 1)
        self._check(x)
        out = self.staging if out is None else out
        bits = out.view(torch.int16).numpy()
        t = self.table
        ids, history = ngram_ids(x, self.contexts[:n], t.eos, t.multipliers, t.head_vocab_sizes, t.head_offsets)
        t.gather(ids.reshape(-1), bits[:n].reshape(-1, t.width))
        self.contexts[:n] = history[:, 1:]  # the R = 1 case of ``PleTable.lookup_tokens_lanes``
        bits[n:] = 0
        self.steps += 1
        if self.release_every and self.steps % self.release_every == 0:
            self.table.release_mappings()
        return out

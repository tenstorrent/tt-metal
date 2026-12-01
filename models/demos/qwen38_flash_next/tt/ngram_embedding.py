# SPDX-License-Identifier: Apache-2.0
"""Exact host-side Qwen4Exp n-gram indices and sparse mmap row lookup."""

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import torch

# Lookups started ahead that may wait for their caller (Qwen38NGramEmbedding.prefetch): two prefill passes of a mesh
# with up to 8 user columns.
PREFETCH_PENDING = 16

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
M1 = 0xBF58476D1CE4E5B9
M2 = 0x94D049BB133111EB


def splitmix64(value):
    value = (value + GAMMA) & MASK64
    value = ((value ^ (value >> 30)) * M1) & MASK64
    value = ((value ^ (value >> 27)) * M2) & MASK64
    return (value ^ (value >> 31)) & MASK64


def multipliers(vocab_size, ngram_size, ple_layer_index, seed):
    half = max(1, (((1 << 63) - 1) // max(vocab_size, 1)) // 2)
    base = seed + 10007 * ple_layer_index
    return [2 * (splitmix64((base + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(ngram_size)]


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


@lru_cache(maxsize=128)
def _hash_constants(
    vocab_size,
    ngram_size,
    heads_per_ngram,
    ngram_vocab_size_base,
    seed,
    ple_layer_index,
):
    """Cache configuration-dependent HF n-gram hashing constants."""
    mult = tuple(multipliers(vocab_size, ngram_size, ple_layer_index, seed))
    heads = (ngram_size - 1) * heads_per_ngram
    sizes = tuple(
        prime_after(
            ngram_vocab_size_base - 1,
            ple_layer_index * heads + i + 1,
        )
        for i in range(heads)
    )

    offsets = []
    offset = 0
    for size in sizes:
        offsets.append(offset)
        offset += size

    return (
        torch.tensor(mult, dtype=torch.long),
        torch.tensor(sizes, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
    )


def hash_indices(
    input_ids,
    *,
    vocab_size,
    ngram_size,
    heads_per_ngram,
    ngram_vocab_size_base,
    seed,
    eos_token_id,
    ple_layer_index=0,
    previous_context=None,
):
    """Return [B,T,(ngram_size-1)*heads_per_ngram] exactly as HF forward.

    previous_context, when provided, is [B,ngram_size-1] preceding token IDs.
    All operations use PyTorch signed int64, matching HF overflow/remainder.
    """
    ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu")
    if ids.ndim != 2:
        raise ValueError("input_ids must be [B,T]")
    if isinstance(eos_token_id, (list, tuple)):
        eos_token_id = eos_token_id[0]
    B, T = ids.shape
    context = ngram_size - 1
    prev = (
        torch.full((B, context), eos_token_id, dtype=torch.long)
        if previous_context is None
        else torch.as_tensor(previous_context, dtype=torch.long)
    )
    if prev.shape != (B, context):
        raise ValueError("previous_context shape mismatch")
    history = torch.cat((prev, ids), dim=1)
    positions = torch.arange(history.shape[1], dtype=torch.long)
    eos_pos = torch.where(history == eos_token_id, positions, -1)
    prev_eos = torch.cat((torch.full((B, 1), -1, dtype=torch.long), torch.cummax(eos_pos, dim=1).values[:, :-1]), dim=1)
    segment_start = prev_eos + 1
    shifted = []
    for shift in range(ngram_size):
        if shift == 0:
            shifted.append(history)
            continue
        source = positions - shift
        gathered = history.gather(1, source.clamp_min(0)[None].expand(B, -1))
        valid = (positions[None] - segment_start >= shift) & (source[None] >= 0)
        shifted.append(torch.where(valid, gathered, torch.full_like(gathered, eos_token_id)))
    mult, sizes, offsets = _hash_constants(
        vocab_size,
        ngram_size,
        heads_per_ngram,
        ngram_vocab_size_base,
        seed,
        ple_layer_index,
    )
    blocks = []
    for n in range(2, ngram_size + 1):
        mixed = shifted[0] * mult[0]
        for pos in range(1, n):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * mult[pos])
        lo = (n - 2) * heads_per_ngram
        hi = lo + heads_per_ngram
        block = torch.remainder(mixed.unsqueeze(-1), sizes[lo:hi])
        blocks.append(block + offsets[lo:hi])
    return torch.cat(blocks, dim=-1)[:, -T:]


@lru_cache(maxsize=128)
def _hash_constants_np(*key):
    """_hash_constants as int64 ndarrays (multipliers, head sizes, head offsets)."""
    return tuple(t.numpy() for t in _hash_constants(*key))


def hash_rows(
    input_ids,
    previous_context,
    *,
    vocab_size,
    ngram_size,
    heads_per_ngram,
    ngram_vocab_size_base,
    seed,
    eos_token_id,
    ple_layer_index=0,
):
    """hash_indices on numpy: ids int64 ndarray [B, T], previous_context int64 ndarray [B, ngram_size - 1] ->
    int64 ndarray [B, T, heads], the same values. A decode step hashes a few tokens per user, where the cost is the
    number of calls and not the data: hash_indices (the reference) makes a few dozen small tensor calls."""
    mult, sizes, offsets = _hash_constants_np(
        vocab_size, ngram_size, heads_per_ngram, ngram_vocab_size_base, seed, ple_layer_index
    )
    T = input_ids.shape[1]
    history = np.concatenate((previous_context, input_ids), axis=1)
    positions = np.arange(history.shape[1])
    # Tokens of its segment before each position: a segment starts after the last EOS before the position.
    last_eos = np.maximum.accumulate(np.where(history == eos_token_id, positions, -1), axis=1)
    before = positions.copy()[None].repeat(history.shape[0], axis=0)
    before[:, 1:] -= last_eos[:, :-1] + 1
    mixed = history * mult[0]  # int64, wrapping as HF's
    blocks = []
    for shift in range(1, ngram_size):
        shifted = np.full_like(history, eos_token_id)
        shifted[:, shift:] = history[:, :-shift]
        shifted[before < shift] = eos_token_id  # before the segment (or the history): EOS
        mixed = mixed ^ (shifted * mult[shift])
        heads = slice((shift - 1) * heads_per_ngram, shift * heads_per_ngram)
        blocks.append(np.remainder(mixed[:, -T:, None], sizes[heads]) + offsets[heads])
    return np.concatenate(blocks, axis=-1)


def hf_hash_indices(hf_embedding, input_ids, previous_context=None):
    """Compute independent indices using parameters taken from an HF module."""
    return hash_indices(
        input_ids,
        vocab_size=hf_embedding.unigram_vocab_size,
        ngram_size=hf_embedding.ngram_size,
        heads_per_ngram=hf_embedding.heads_per_ngram,
        ngram_vocab_size_base=hf_embedding.ngram_vocab_size_base,
        seed=hf_embedding.seed,
        eos_token_id=hf_embedding.eos_token_id,
        ple_layer_index=hf_embedding.ple_layer_index,
        previous_context=previous_context,
    )


def sparse_rows(table, indices, *, row_width=160, heads=16):
    if indices.ndim != 3 or indices.shape[-1] != heads:
        raise ValueError("Expected [B,T,heads] indices")
    flat = indices.detach().cpu().long().reshape(-1)
    unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)
    rows = table(unique) if callable(table) else table[unique]
    rows = torch.as_tensor(rows)
    if rows.dtype == torch.uint16:
        raise TypeError(
            "N-gram rows contain raw uint16 values, which may represent "
            "BF16 bit patterns. Convert the table to torch.bfloat16 "
            "before calling sparse_rows."
        )
    if rows.shape != (unique.numel(), row_width):
        raise ValueError("Unexpected sparse row shape")
    return rows[inverse].reshape(*indices.shape[:2], heads * row_width)


def checkpoint_ngram_rows(checkpoint, indices, *, row_width=160, heads=16):
    return sparse_rows(checkpoint.ngram_table(), indices, row_width=row_width, heads=heads)


# ---------------------------------------------------------------------------
# TTNN mesh-facing adapter (host hash + sparse checkpoint lookup).
# ---------------------------------------------------------------------------
from dataclasses import dataclass


@dataclass(frozen=True)
class NGramConfig:
    vocab_size: int
    ngram_vocab_size_base: int
    seed: int
    eos_token_id: int
    ngram_size: int = 3
    heads_per_ngram: int = 8
    embed_dim: int = 2560
    ple_layer_index: int = 0

    @property
    def heads(self):
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def row_width(self):
        if self.embed_dim % self.heads:
            raise ValueError("embed_dim must be divisible by the number of n-gram heads")
        return self.embed_dim // self.heads

    @classmethod
    def from_args(cls, args, ple_layer_index=0):
        eos = args.eos_token_id
        return cls(
            vocab_size=getattr(args, "vocab_size", getattr(args, "vocab", None)),
            ngram_vocab_size_base=args.ngram_vocab_size_base,
            seed=args.seed,
            eos_token_id=eos[0] if isinstance(eos, (tuple, list)) else eos,
            ngram_size=getattr(args, "ngram_size", 3),
            heads_per_ngram=getattr(args, "heads_per_ngram", 8),
            embed_dim=getattr(args, "ple_embed_dim", 2560),
            ple_layer_index=ple_layer_index,
        )


class Qwen38NGramEmbedding:
    """Host-side HF-exact n-gram hashing and sparse checkpoint lookup.

    `checkpoint.ngram_table()` must return a CPU indexable table with
    decoded floating-point values, or a callable accepting CPU int64 row
    indices and returning [num_rows, row_width] floating-point values.
    Raw uint16 BF16 storage must be viewed as torch.bfloat16 before lookup.
    The full table is never materialized.

    `forward(input_ids)` accepts [DP,T] token IDs and returns embeddings
    sharded across DP rows and replicated across TP columns.
    Each device receives [1,1,T,embed_dim].
    CPU token context is [DP,ngram_size-1].
    Caller owns the context and passes it to the next decode call.
    """

    def __init__(
        self,
        mesh,
        cfg: NGramConfig,
        checkpoint,
        *,
        dtype=None,
        residency="mmap",
        lookup_backend="index",
        pread_path=None,
        pread_offset=0,
    ):
        if residency not in ("mmap", "copy"):
            raise ValueError(f"Unsupported N-gram residency mode: {residency}")

        self.mesh = mesh
        self.cfg = cfg
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.residency = residency
        if lookup_backend not in ("index", "pread"):
            raise ValueError(f"Unsupported lookup backend: {lookup_backend}")
        if lookup_backend == "pread" and (pread_path is None or residency != "mmap"):
            raise ValueError("pread requires pread_path and residency='mmap'")
        if pread_offset < 0:
            raise ValueError("pread_offset must be nonnegative")
        self.lookup_backend = lookup_backend
        self.pread_path = pread_path
        self.pread_offset = pread_offset
        self._pread_fd = None
        self._executor = None
        self._table = None
        # Lookups started ahead (prefetch): [(ids, context or None, future)], oldest first; their thread.
        self._prefetched = []
        self._prefetch_lock = threading.Lock()
        self._prefetch_executor = None
        # Host seconds the callers waited (stats): the lookups, the ones started ahead among them, the uploads.
        self._stats = {"lookups": 0, "lookup_s": 0.0, "ahead": 0, "uploads": 0, "upload_s": 0.0}
        self.startup_seconds = None
        self.resident_table_bytes = 0

    @property
    def table(self):
        if self._table is None:
            self.initialize()
        return self._table

    def initialize(self, chunk_rows=65536):
        """Load the table, optionally copying it into process-owned CPU memory."""
        import time

        if self._table is not None:
            return

        start = time.perf_counter()
        source = self.checkpoint.ngram_table()

        if self.residency == "copy":
            if not isinstance(source, torch.Tensor):
                from models.demos.qwen38_flash_next.tt.weight_mapping import ResidentNGramTable

                if not hasattr(source, "_maps"):
                    raise TypeError("Resident-copy mode requires a CPU tensor or sharded N-gram table")

                if source.dim != self.cfg.row_width:
                    raise ValueError("Unexpected N-gram table dimensions")

                resident = ResidentNGramTable(source, chunk_rows=chunk_rows)
                self._table = resident
                self.resident_table_bytes = resident.resident_table_bytes
                self.startup_seconds = time.perf_counter() - start
                return
            if source.device.type != "cpu":
                raise ValueError("Resident-copy mode requires a CPU table")
            if source.dtype != torch.bfloat16:
                raise TypeError("Resident-copy mode requires BF16 values")
            if source.ndim != 2 or source.shape[1] != self.cfg.row_width:
                raise ValueError("Unexpected N-gram table dimensions")
            if chunk_rows <= 0:
                raise ValueError("chunk_rows must be positive")

            resident = torch.empty(
                source.shape,
                dtype=torch.bfloat16,
                device="cpu",
            )

            for start_row in range(0, source.shape[0], chunk_rows):
                end_row = min(start_row + chunk_rows, source.shape[0])
                resident[start_row:end_row].copy_(source[start_row:end_row])

            self._table = resident
            self.resident_table_bytes = resident.numel() * resident.element_size()
        else:
            self._table = source

        self.startup_seconds = time.perf_counter() - start

    def indices(self, input_ids, previous_context=None):
        """Table rows of the tokens: [B, T] ids (+ [B, ngram_size - 1] preceding ids, EOS when None) -> int64
        [B, T, heads], as hash_indices (through hash_rows)."""
        cfg = self.cfg
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu")
        if ids.ndim != 2:
            raise ValueError("input_ids must be [B,T]")
        context = cfg.ngram_size - 1
        if previous_context is None:
            prev = np.full((ids.shape[0], context), cfg.eos_token_id, dtype=np.int64)
        else:
            prev = torch.as_tensor(previous_context, dtype=torch.long, device="cpu").numpy()
        if prev.shape != (ids.shape[0], context):
            raise ValueError("previous_context shape mismatch")
        rows = hash_rows(
            ids.numpy(),
            prev,
            vocab_size=cfg.vocab_size,
            ngram_size=cfg.ngram_size,
            heads_per_ngram=cfg.heads_per_ngram,
            ngram_vocab_size_base=cfg.ngram_vocab_size_base,
            seed=cfg.seed,
            eos_token_id=cfg.eos_token_id,
            ple_layer_index=cfg.ple_layer_index,
        )
        return torch.from_numpy(rows)

    def _pread_rows(self, indices):
        """Read unique BF16 rows from a contiguous raw checkpoint."""
        import os

        if indices.ndim != 3 or indices.shape[-1] != self.cfg.heads:
            raise ValueError("Expected [B,T,heads] indices")

        if self._pread_fd is None:
            self._pread_fd = os.open(self.pread_path, os.O_RDONLY)

        flat = indices.detach().cpu().long().reshape(-1)
        unique, inverse = torch.unique(flat, sorted=True, return_inverse=True)

        row_width = self.cfg.row_width
        row_bytes = row_width * 2
        rows = torch.empty(
            (unique.numel(), row_width),
            dtype=torch.int16,
        )

        for i, row_index in enumerate(unique.tolist()):
            if row_index < 0:
                raise ValueError("Negative N-gram row index")

            offset = self.pread_offset + row_index * row_bytes
            raw = os.pread(self._pread_fd, row_bytes, offset)

            if len(raw) != row_bytes:
                raise EOFError(f"Short pread for N-gram row {row_index}")

            values = np.frombuffer(raw, dtype="<i2").copy()
            rows[i] = torch.from_numpy(values)

        values = rows.view(torch.bfloat16)
        return values[inverse].reshape(
            *indices.shape[:2],
            self.cfg.embed_dim,
        )

    def lookup(self, indices):
        if self.lookup_backend == "pread":
            return self._pread_rows(indices)

        cfg = self.cfg
        gather = getattr(self.table, "rows", None)
        if gather is not None:
            # A memory-mapped table gathers rows in any order at a cost per row (NgramTable.rows): no unique / sort
            # of the indices and no inverse gather (sparse_rows; a repeated row is read again, the same bits).
            if indices.ndim != 3 or indices.shape[-1] != cfg.heads:
                raise ValueError("Expected [B,T,heads] indices")
            bits = gather(indices.detach().cpu().long().reshape(-1).numpy())
            return torch.from_numpy(bits).view(torch.bfloat16).reshape(*indices.shape[:2], cfg.embed_dim)
        return sparse_rows(
            self.table,
            indices,
            row_width=cfg.row_width,
            heads=cfg.heads,
        )

    def preload(self, background=True):
        """Load the table and, for a memory-mapped checkpoint table, read it into the page cache (NgramTable.preload);
        other tables (a resident copy, a test tensor) are already in memory -> its NgramPreload (wait() waits for the
        reads) or None."""
        table = self.table
        preload = getattr(table, "preload", None)
        return preload(background=background) if preload is not None else None

    def close(self):
        """Wait for outstanding lookups and release the worker."""
        executor = getattr(self, "_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._executor = None
        self.drop_prefetched()
        executor = getattr(self, "_prefetch_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._prefetch_executor = None

        fd = getattr(self, "_pread_fd", None)
        if fd is not None:
            import os

            os.close(fd)
            self._pread_fd = None

    def start_lookup(self, input_ids, previous_context=None):
        """Schedule host hashing and lookup before device execution."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ngram-lookup",
            )

        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu").clone()

        context = (
            None
            if previous_context is None
            else torch.as_tensor(previous_context, dtype=torch.long, device="cpu").clone()
        )

        return self._executor.submit(self.forward_host, ids, context)

    def finish_lookup(self, pending):
        """Wait for host lookup and upload embeddings to Galaxy."""
        host, next_context = pending.result()
        return self._upload(host), next_context

    def _upload(self, host):
        """Upload DP-sharded embeddings to the TTNN mesh."""
        import ttnn

        dp_size = self.mesh.shape[0]
        batch_size, seq_len, embed_dim = host.shape

        if batch_size != dp_size:
            raise ValueError(f"Expected {dp_size} token streams, got {batch_size}")

        start = time.perf_counter()
        host = host.reshape(batch_size, 1, seq_len, embed_dim).contiguous()

        embedding = ttnn.as_tensor(
            host,
            device=self.mesh,
            dtype=self.dtype if self.dtype is not None else ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh,
                dims=(0, None),
                mesh_shape=tuple(self.mesh.shape),
            ),
        )
        self._stats["uploads"] += 1
        self._stats["upload_s"] += time.perf_counter() - start
        return embedding

    def prefetch(self, input_ids, previous_context=None):
        """Start forward_host(input_ids, previous_context) on a thread now. The next forward_host (or forward) call
        with equal ids and context takes that result instead of looking the rows up; every other call looks its rows
        up as before, so a lookup started for inputs nobody asks for only costs its work. For a prefill, whose tokens
        are known before its passes run: the lookup of pass k + 1 goes on while pass k is issued. At most
        PREFETCH_PENDING results wait (42 MB each at 8 x 1024 tokens); the oldest is dropped past that."""
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu").clone()
        context = (
            None
            if previous_context is None
            else torch.as_tensor(previous_context, dtype=torch.long, device="cpu").clone()
        )
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ngram-ahead")
        future = self._prefetch_executor.submit(self._lookup_host, ids, context)
        with self._prefetch_lock:
            self._prefetched.append((ids, context, future))
            dropped = self._prefetched[:-PREFETCH_PENDING]
            del self._prefetched[:-PREFETCH_PENDING]
        for _, _, old in dropped:
            old.cancel()

    def drop_prefetched(self):
        """Forget the lookups started ahead that nobody took (the end of a prefill, or one that failed)."""
        with self._prefetch_lock:
            dropped, self._prefetched = self._prefetched, []
        for _, _, future in dropped:
            future.cancel()

    def _take_prefetched(self, ids, previous_context):
        """The lookup started ahead for exactly these ids and context (removed from the waiting ones), or None."""
        if not self._prefetched:
            return None
        context = None if previous_context is None else torch.as_tensor(previous_context, dtype=torch.long)
        with self._prefetch_lock:
            for i, (ahead_ids, ahead_context, future) in enumerate(self._prefetched):
                same_context = (
                    ahead_context is None
                    if context is None
                    else ahead_context is not None and torch.equal(ahead_context, context)
                )
                if same_context and torch.equal(ahead_ids, ids):
                    del self._prefetched[i]
                    return future
        return None

    def stats(self):
        """Host time the callers of this embedding waited so far: {"lookups": calls, "lookup_s": their seconds (a
        lookup started ahead counts what was left to wait), "ahead": the calls that took a lookup started ahead,
        "uploads", "upload_s": the host-to-device writes of forward / finish_lookup}."""
        return dict(self._stats)

    def forward_host(self, input_ids, previous_context=None):
        """Token ids [B, T] after the contexts previous_context [B, ngram_size - 1] (EOS when None) -> (bf16
        embeddings [B, T, embed_dim], the contexts after the ids [B, ngram_size - 1])."""
        start = time.perf_counter()
        ids = torch.as_tensor(input_ids, dtype=torch.long, device="cpu")
        if ids.ndim != 2:
            raise ValueError("Expected input_ids [B,T]")
        ahead = self._take_prefetched(ids, previous_context)
        result = ahead.result() if ahead is not None else self._lookup_host(ids, previous_context)
        self._stats["lookups"] += 1
        self._stats["ahead"] += ahead is not None
        self._stats["lookup_s"] += time.perf_counter() - start
        return result

    def _lookup_host(self, ids, previous_context):
        """forward_host's hash and row lookup (no lookup started ahead is taken: its thread runs this)."""
        indices = self.indices(ids, previous_context)
        embeddings = self.lookup(indices)
        context_len = self.cfg.ngram_size - 1
        if previous_context is None:
            previous_context = torch.full((ids.shape[0], context_len), self.cfg.eos_token_id, dtype=torch.long)
        else:
            previous_context = torch.as_tensor(previous_context, dtype=torch.long, device="cpu")
        next_context = torch.cat([previous_context, ids], dim=1)[:, -context_len:].clone()
        return embeddings, next_context

    def forward(self, input_ids, previous_context=None):
        """forward_host, uploaded: -> (embeddings on the mesh, [1, 1, T, embed_dim] per chip, the row's on every chip
        of a mesh row; the contexts after the ids)."""
        host, next_context = self.forward_host(input_ids, previous_context)
        return self._upload(host), next_context

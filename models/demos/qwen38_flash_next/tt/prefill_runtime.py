# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Runtime-position contract for chunked prefill.

This module tracks host-side positions. It does not make TTNN
cache writes or QSA indexer operations dynamically addressable.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillRuntimePosition:
    start: int
    chunk_size: int
    valid_len: int
    compress_ratio: int = 4

    def __post_init__(self):
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.chunk_size <= 0 or self.chunk_size % 128:
            raise ValueError("chunk_size must be a positive multiple of 128")
        if not 0 < self.valid_len <= self.chunk_size:
            raise ValueError("invalid valid_len")
        if self.compress_ratio <= 0:
            raise ValueError("compress_ratio must be positive")

    @property
    def physical_end(self):
        return self.start + self.chunk_size

    @property
    def logical_end(self):
        return self.start + self.valid_len

    @property
    def first_block(self):
        return self.start // self.compress_ratio

    @property
    def last_block(self):
        return (self.physical_end + self.compress_ratio - 1) // self.compress_ratio

    @property
    def is_partial(self):
        return self.valid_len != self.chunk_size


class PrefillPositionTracker:
    """Validate monotonic chunk progression within one request."""

    def __init__(self):
        self.position = 0
        self.chunks = 0

    def reset(self):
        self.position = 0
        self.chunks = 0

    def validate(self, position):
        if position.start != self.position:
            raise ValueError(f"expected chunk at {self.position}, " f"received {position.start}")

    def advance(self, position):
        self.validate(position)
        self.position = position.logical_end
        self.chunks += 1


@dataclass(frozen=True)
class PrefillTraceCapabilities:
    """Capabilities required for multi-chunk trace replay."""

    persistent_token_ids: bool = True
    runtime_rope: bool = False
    runtime_qsa_cache_offsets: bool = False
    runtime_qsa_block_selection: bool = False
    runtime_kv_cache_offsets: bool = False
    replay_safe_ple: bool = False
    replay_safe_gdn: bool = False
    trace_safe_sparse_moe: bool = False

    @property
    def supports_multichunk_replay(self):
        return all(
            (
                self.persistent_token_ids,
                self.runtime_rope,
                self.runtime_qsa_cache_offsets,
                self.runtime_qsa_block_selection,
                self.runtime_kv_cache_offsets,
                self.replay_safe_ple,
                self.replay_safe_gdn,
                self.trace_safe_sparse_moe,
            )
        )

    def missing(self):
        return [name for name, enabled in vars(self).items() if not enabled]


@dataclass(frozen=True)
class PrefillTraceKey:
    """Static execution signature for one prefill trace."""

    start: int
    chunk_size: int
    valid_len: int
    sparse_moe: bool

    def __post_init__(self):
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.chunk_size <= 0 or self.chunk_size % 128:
            raise ValueError("chunk_size must be a positive multiple of 128")
        if not 0 < self.valid_len <= self.chunk_size:
            raise ValueError("invalid valid_len")

    @classmethod
    def from_position(cls, position, sparse_moe=True):
        return cls(
            start=position.start,
            chunk_size=position.chunk_size,
            valid_len=position.valid_len,
            sparse_moe=sparse_moe,
        )


class PrefillTraceRegistry:
    """Registry of traces captured for fixed execution signatures.

    Registration does not establish replay safety. Callers must separately
    validate persistent buffers and state restoration.
    """

    def __init__(self):
        self._captures = {}

    def register(self, key, capture):
        if key in self._captures:
            raise ValueError(f"duplicate prefill trace key: {key}")
        self._captures[key] = capture

    def get(self, key):
        return self._captures.get(key)

    def contains(self, key):
        return key in self._captures

    def release(self):
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()


@dataclass(frozen=True)
class PrefillChunkExecution:
    """Execution decision for a chunked prefill operation."""

    start: int
    physical_len: int
    valid_len: int
    trace_chunk_size: int
    cache_capacity: int

    def __post_init__(self):
        if self.start < 0:
            raise ValueError("start must be non-negative")
        if self.physical_len <= 0 or self.physical_len % 128:
            raise ValueError("physical_len must be a positive multiple of 128")
        if not 0 < self.valid_len <= self.physical_len:
            raise ValueError("invalid valid_len")
        if self.trace_chunk_size <= 0 or self.trace_chunk_size % 128:
            raise ValueError("invalid trace_chunk_size")
        if self.cache_capacity <= 0:
            raise ValueError("invalid cache_capacity")
        if self.start + self.physical_len > self.cache_capacity:
            raise ValueError("chunk exceeds cache capacity")

    @property
    def use_fixed_trace_shape(self):
        """Only full-size chunks can use the fixed trace shape."""
        return self.physical_len == self.trace_chunk_size

    @property
    def logical_end(self):
        return self.start + self.valid_len

    @property
    def physical_end(self):
        return self.start + self.physical_len


def plan_prefill_execution(chunks, trace_chunk_size, cache_capacity):
    """Convert chunk metadata into capacity-checked execution decisions."""
    return [
        PrefillChunkExecution(
            start=chunk.start,
            physical_len=chunk.chunk_size,
            valid_len=chunk.valid_len,
            trace_chunk_size=trace_chunk_size,
            cache_capacity=cache_capacity,
        )
        for chunk in chunks
    ]

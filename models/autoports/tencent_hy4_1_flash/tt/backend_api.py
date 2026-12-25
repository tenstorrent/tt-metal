# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""What the device model implements for tt/generator_vllm.py. Rules and reasons: serve/CONTRACT.md sections 1-3, 9."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

PAD_ID = 120002  # n-gram history before position 0
WINDOW = 511  # past positions a sliding-window layer reads


@dataclass(frozen=True)
class BackendPlan:
    """Sizes the server is configured from, known before the mesh is opened."""

    slots: int
    kv_block: int  # tokens per vLLM block
    pool_tokens: int  # shared by all slots, without the plugin's extra block per user
    max_len: int
    prefill_chunk: int  # C, the largest and the usual prefill call
    decode_buckets: tuple
    ring: int  # positions kept per slot for the sliding-window layers
    snapshots: int
    vocab: int = 120832

    def __post_init__(self):
        if self.kv_block % 4 or self.prefill_chunk % self.kv_block:
            raise ValueError(f"block {self.kv_block} / chunk {self.prefill_chunk}: need 4 | block | chunk")
        if self.pool_tokens % self.kv_block or self.max_len % self.kv_block or self.max_len > self.pool_tokens:
            raise ValueError(f"pool {self.pool_tokens} / max_len {self.max_len} do not fit blocks of {self.kv_block}")
        # a snapshot edge lies up to one block behind the last token, plus two steps in flight
        if self.ring < WINDOW + self.kv_block + 2:
            raise ValueError(f"ring {self.ring} < {WINDOW} + {self.kv_block} + 2")
        if max(self.decode_buckets) != self.slots or tuple(sorted(self.decode_buckets)) != tuple(self.decode_buckets):
            raise ValueError(f"decode buckets {self.decode_buckets} must ascend to the slot count {self.slots}")


@dataclass(frozen=True)
class Sampling:
    temperature: float  # 0.0 = greedy
    seed: int  # signed 64 bit; always set


GREEDY = Sampling(0.0, 0)


@dataclass
class Reload:
    """New host state for every row of a decode batch (row-aligned, length = bucket)."""

    slot_index: np.ndarray  # int32 [B], physical slot; inactive rows hold -1
    position: np.ndarray  # int32 [B], where last3[:, 2] is consumed; -1 = inactive
    last3: np.ndarray  # int32 [B, 3], ids at position-2, position-1, position
    sampling: list  # B x Sampling


@dataclass
class DecodeStep:
    bucket: int
    want: str  # "token" | "logits"
    reload: Optional[Reload]  # None = steady: device-resident state only


class Backend(ABC):
    @classmethod
    @abstractmethod
    def plan(cls, text_config: dict, num_chips: int, max_len: int, slots: int) -> BackendPlan: ...

    @abstractmethod
    def __init__(self, mesh, model_path: str, text_config: dict, plan: BackendPlan): ...

    @abstractmethod
    def allocate(self, num_blocks: int) -> None:
        """Paged latents and indexer keys for num_blocks (block 0 is never written), rings, snapshot entries."""

    @abstractmethod
    def warmup(self, trace: bool) -> None:
        """Called with False, then True. Every shape used later is compiled in the first call."""

    @abstractmethod
    def write_pages(self, slot: int, first_col: int, blocks: np.ndarray) -> None:
        """Table columns first_col.. of this slot, for the programs submitted after this call."""

    @abstractmethod
    def prefill(self, slot: int, tokens: np.ndarray, start: int, end: int, want: str, sampling: Optional[Sampling]):
        """Compute positions [start, end) of `slot`; tokens holds the ids of positions start-2 .. end-1.
        want "none" -> None, "token" -> int, "logits" -> float32 numpy [vocab], for the token after end-1. Blocking."""

    @abstractmethod
    def decode(self, step: DecodeStep) -> Any:
        """Submit one step without waiting; returns a handle."""

    @abstractmethod
    def read_begin(self, handle) -> tuple:
        """Start the transfer to the host: (host_handle, list of ttnn events, possibly empty)."""

    @abstractmethod
    def read_end(self, host_handle) -> np.ndarray:
        """tokens int32 [B] or logits float32 [B, vocab]. May run on another thread."""

    @abstractmethod
    def snapshot_save(self, slot: int, pos: int, snap: int) -> None:
        """Copy the ring window [pos-511, pos) of `slot` to entry `snap`."""

    @abstractmethod
    def snapshot_load(self, snap: int, slot: int, pos: int) -> None:
        """Seat `slot` at `pos` from entry `snap`; its next prefill starts there."""

    @abstractmethod
    def release(self, slot: int) -> None:
        """The request left this slot (it may have a decode step in flight)."""

    def stats(self) -> dict:
        return {}

    @abstractmethod
    def close(self) -> None:
        """Free traces and buffers; the mesh is still open."""

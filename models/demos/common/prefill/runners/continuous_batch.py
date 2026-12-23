# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Single-owner admission for fresh prefill requests. The completion reader posts retired ranges to the owner."""

from collections import deque
from dataclasses import dataclass, field
from random import Random
from typing import NamedTuple, Sequence


class ChunkPush(NamedTuple):
    slot_id: int
    chunk_idx: int
    actual_start: int
    actual_end: int
    actual_isl: int


@dataclass
class _Request:
    request_id: int
    tokens: tuple[int, ...]
    position: int = 0
    outstanding: set[tuple[int, int]] = field(default_factory=set)
    status: str = "active"

    @property
    def ready(self) -> bool:
        return self.status == "active" and self.position < len(self.tokens)


class RequestResult(NamedTuple):
    request_id: int
    status: str
    length: int


class ContinuousBatch:
    """A bounded set of live requests. Callers keep waiting prompts upstream until a slot is free.

    Issue and retire run on the producer thread. The ordered pipeline owns all reads of the caches:
    subsequent forwards on each stage are queued after the previous forward's reads. The completion
    stream has no replay. A key is reusable only after every issued range has left the reader.
    """

    def __init__(self, num_slots: int, chunk_size: int, max_seq_len: int, width: int):
        if num_slots < 1 or chunk_size < 1 or max_seq_len < chunk_size or width not in (1, 2):
            raise ValueError("expected positive slots, at least one chunk of context and width one or two")
        self.chunk_size = chunk_size
        self.width = width
        self.max_length = max_seq_len // chunk_size * chunk_size
        self._free = deque(range(num_slots))
        self._requests: dict[int, _Request] = {}
        self._ready = deque()

    @property
    def free_slot(self) -> int | None:
        return self._free[0] if self._free else None

    @property
    def active(self) -> bool:
        return bool(self._requests)

    def submit(self, request_id: int, tokens: Sequence[int]) -> int:
        if not 0 < len(tokens) <= self.max_length:
            raise ValueError(f"invalid request length {len(tokens)} for {self.max_length} tokens")
        if any(req.request_id == request_id for req in self._requests.values()):
            raise ValueError(f"duplicate live request {request_id}")
        if not self._free:
            raise BufferError("no free prefill slot")
        req = _Request(request_id, tuple(tokens))
        slot = self._free.popleft()
        self._requests[slot] = req
        self._ready.append(slot)
        return slot

    def tokens(self, slot: int) -> tuple[int, ...]:
        return self._requests[slot].tokens

    def issue(self, shuffle: Random | None = None) -> list[ChunkPush]:
        """Select one chunk per ready slot before using spare capacity for a contiguous second chunk."""
        if shuffle is not None:
            shuffle.shuffle(self._ready)
        pushes = []
        while self._ready and len(pushes) < self.width:
            slot = self._ready.popleft()
            req = self._requests[slot]
            start = req.position
            req.position = min(start + self.chunk_size, len(req.tokens))
            req.outstanding.add((start, req.position))
            pushes.append(ChunkPush(slot, start // self.chunk_size, start, req.position, len(req.tokens)))
            if req.ready:
                self._ready.append(slot)
        return pushes

    def cancel(self, request_id: int) -> RequestResult | None:
        for slot, req in self._requests.items():
            if req.request_id == request_id:
                if req.ready:
                    self._ready.remove(slot)
                req.status = "cancelled"
                return self._release_if_done(slot, req)
        raise KeyError(request_id)

    def retire(self, key: tuple[int, int, int], failed: bool = False) -> RequestResult | None:
        slot, start, end = key
        req = self._requests.get(slot)
        if req is None or (start, end) not in req.outstanding:
            raise ValueError(f"unexpected completion for {key}")
        req.outstanding.remove((start, end))
        if failed:
            if req.ready:
                self._ready.remove(slot)
            req.status = "failed"
        return self._release_if_done(slot, req)

    def _release_if_done(self, slot: int, req: _Request) -> RequestResult | None:
        if req.ready or req.outstanding:
            return None
        del self._requests[slot]
        self._free.append(slot)
        return RequestResult(req.request_id, "completed" if req.status == "active" else req.status, len(req.tokens))

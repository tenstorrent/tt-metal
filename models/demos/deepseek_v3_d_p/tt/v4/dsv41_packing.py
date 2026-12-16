# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Logical V4.1 packed prefill in engine order, before device placement."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import PAD_ID, PrefillReplayChunk

KV_BLOCK = 64


@dataclass(frozen=True)
class PrefillSegment:
    """One slot's real input IDs, including replay, without padding."""

    replay: PrefillReplayChunk
    token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        ids = tuple(self.token_ids)
        if len(ids) != len(self.replay.positions):
            raise ValueError("Expected one token ID per real position")
        if any(type(t) is not int or not 0 <= t < PAD_ID for t in ids):
            raise ValueError("Expected real uint32 token IDs without PAD_ID")
        object.__setattr__(self, "token_ids", ids)

    @property
    def cap(self) -> int:
        """End of the last complete KV block, in absolute token coordinates."""
        return self.replay.chunk.actual_end // KV_BLOCK * KV_BLOCK

    def _split(self, end: int) -> tuple[PrefillSegment, PrefillSegment]:
        r = self.replay
        count = end - r.chunk.actual_start
        first = replace(r, chunk=replace(r.chunk, actual_end=end), chunk_size=count)
        rest = replace(
            r,
            chunk=replace(r.chunk, actual_start=end),
            chunk_size=r.chunk_size - count,
            prev_token_ids=self.token_ids[count - 3 : count],
        )
        return PrefillSegment(first, self.token_ids[:count]), PrefillSegment(rest, self.token_ids[count:])


@dataclass(frozen=True)
class PackedPrefill:
    """One forward. Only real input rows count against the shared row budget."""

    segments: tuple[PrefillSegment, ...]
    rows: int
    max_segments: int

    def __post_init__(self) -> None:
        segments = tuple(self.segments)
        object.__setattr__(self, "segments", segments)
        if type(self.max_segments) is not int or self.max_segments not in (6, 8):
            raise ValueError("Expected a segment capacity of 6 or 8")
        if not 1 <= len(segments) <= self.max_segments:
            raise ValueError(f"Expected 1..{self.max_segments} segments")
        if type(self.rows) is not int or sum(len(s.token_ids) for s in segments) > self.rows:
            raise ValueError("Segments exceed the row budget")
        if len({s.replay.chunk.slot_id for s in segments}) != len(segments):
            raise ValueError("Expected distinct slots in one forward")

    @classmethod
    def fill(
        cls, requests: Sequence[PrefillSegment], *, rows: int, max_segments: int
    ) -> tuple[PackedPrefill, tuple[PrefillSegment, ...]]:
        """Take a FIFO prefix. Split only at an absolute KV block boundary.

        A split counts the full engine length of earlier segments, even when
        their last partial blocks are omitted from model computation.
        """
        taken = []
        left = rows
        rest = tuple(requests)
        while rest and len(taken) < max_segments and left > 0:
            segment = rest[0]
            if len(segment.token_ids) > left:
                start = segment.replay.chunk.actual_start
                end = (start + left) // KV_BLOCK * KV_BLOCK
                if end > start:
                    first, continuation = segment._split(end)
                    taken.append(first)
                    rest = (continuation,) + rest[1:]
                break
            taken.append(segment)
            left -= len(segment.token_ids)
            rest = rest[1:]
        return cls(tuple(taken), rows, max_segments), rest

    def capped_segments(self) -> Iterator[tuple[range, PrefillSegment]]:
        """Compact complete blocks for cap handoff, with their packed model row ranges.

        A tail-only slot still appears in segments for engine completion, but
        contributes no model rows or writes. Each range is a separate causal domain.
        """
        offset = 0
        for segment in self.segments:
            c = segment.replay.chunk
            cap = segment.cap
            if cap <= c.actual_start:
                continue
            if cap < c.actual_end:
                segment, _ = segment._split(cap)
            end = offset + len(segment.token_ids)
            yield range(offset, end), segment
            offset = end

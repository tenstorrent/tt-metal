# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Logical V4.1 chunk metadata in absolute token coordinates, before packing."""

from dataclasses import KW_ONLY, dataclass, field

from models.demos.common.prefill.prefill_chunk import CHUNK_START_ALIGN, PrefillChunk, validate_chunks

PAD_ID = 0xFFFFFFFF
WINDOW_SIZE = 128


def replay_start(cached_prefix: int) -> int:
    """First forward position at admission, before a possible pullback at the sequence limit."""
    if type(cached_prefix) is not int or cached_prefix < 0 or cached_prefix % CHUNK_START_ALIGN:
        raise ValueError(f"cached_prefix must be a nonnegative multiple of {CHUNK_START_ALIGN}")
    return max(0, cached_prefix - WINDOW_SIZE)


@dataclass(frozen=True)
class PrefillReplayChunk:
    """One real chunk. The engine repeats the admission prefix on every chunk of a request.

    Engram gets the three IDs immediately before actual_start, oldest first, even
    on replay. At position zero all three are PAD_ID. No slot history is retained.
    """

    chunk: PrefillChunk
    _: KW_ONLY
    chunk_size: int
    num_users: int = field(compare=False, repr=False)
    max_seq_len: int = field(compare=False, repr=False)
    cached_prefix: int
    prev_token_ids: tuple[int, int, int]

    def __post_init__(self) -> None:
        num_users, max_seq_len = self.num_users, self.max_seq_len
        c = self.chunk
        if any(
            type(n) is not int
            for n in (c.slot_id, c.actual_start, c.actual_end, self.chunk_size, num_users, max_seq_len)
        ):
            raise ValueError("Expected integer slot, bounds and capacities")
        validate_chunks([c], chunk_size=self.chunk_size, forward_chunks=1, num_users=num_users, max_seq_len=max_seq_len)
        replay_start(self.cached_prefix)
        if self.cached_prefix > max_seq_len:
            raise ValueError("cached_prefix exceeds the slot capacity")
        ids = tuple(self.prev_token_ids)
        if len(ids) != 3 or any(type(t) is not int or not 0 <= t <= PAD_ID for t in ids):
            raise ValueError("Expected three uint32 previous token IDs")
        if any((t == PAD_ID) != (c.actual_start == 0) for t in ids):
            raise ValueError("Previous token IDs must be PAD_ID exactly at a zero start")
        object.__setattr__(self, "prev_token_ids", ids)

    @property
    def positions(self) -> range:
        """Encoder inputs and private window writes, including replay."""
        return range(self.chunk.actual_start, self.chunk.actual_end)

    @property
    def padding(self) -> range:
        """Ignore these rows for embedding, Engram, attention and all cache writes."""
        return range(self.chunk.actual_end, self.chunk.actual_start + self.chunk_size)

    @property
    def window_carry(self) -> range:
        """Prior positions visible to the first query. Replay truncates every encoder window."""
        start = self.chunk.actual_start
        if start < self.cached_prefix:
            return range(start, start)
        return range(max(0, start - WINDOW_SIZE + 1), start)

    def history_writes(self, ratio: int) -> range:
        """Absolute first token of each complete writable KV/index group.

        Ratio one gives the layer 20 head's input positions. An empty range
        skips that head. For ratio two the last unmatched token cannot emit.
        """
        if type(ratio) is not int or ratio not in (1, 2):
            raise ValueError("Expected compression ratio 1 or 2")
        start = max(self.cached_prefix, self.chunk.actual_start)
        end = self.chunk.actual_end
        return range(start, end - end % ratio, ratio)

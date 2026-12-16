# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-side logical window KV for V4.1 Flash encoder prefill."""

from dataclasses import dataclass

import torch

from models.demos.deepseek_v3_d_p.tt.v4.dsv41_chunks import WINDOW_SIZE, PrefillReplayChunk, replay_start


@dataclass(frozen=True)
class AttentionWindow:
    """Gather kv[indices] and mask logits where valid is false before softmax.

    kv is [carry + real tokens, 512] in time order. Both indices and valid
    are [real tokens, 128], oldest key first. Even masked indices are in bounds.
    """

    kv: torch.Tensor
    indices: torch.Tensor
    valid: torch.Tensor


@dataclass
class _Tail:
    end: int
    rows: torch.Tensor


class WindowCache:
    """One encoder layer. Slot updates are serialized by the caller.

    A fresh start or bounded replay replaces the slot. For a cancelled request
    invalidate the slot before admitting another continuation.
    """

    def __init__(self) -> None:
        self._tails: dict[int, _Tail] = {}
        self._pins: dict[int, _Tail] = {}

    def invalidate(self, slot_id: int) -> None:
        self._tails.pop(slot_id, None)
        self._pins.pop(slot_id, None)

    def has_snapshot(self, slot_id: int, end: int) -> bool:
        """Whether the live ring can supply the snapshot at this exact boundary."""
        tail = self._tails.get(slot_id)
        return tail is not None and tail.end == end

    def snapshot(self, slot_id: int) -> torch.Tensor:
        """Independent ring at the last real end, position p in row p % 128."""
        tail = self._tails[slot_id]
        ring = tail.rows.new_zeros((WINDOW_SIZE, 512))
        ring[torch.arange(tail.end - len(tail.rows), tail.end) % WINDOW_SIZE] = tail.rows
        return ring

    @torch.no_grad()
    def update(self, replay: PrefillReplayChunk, kv: torch.Tensor) -> AttentionWindow:
        """Consume one segment of projected window KV, optionally padded to chunk_size.

        Retains input precision. Only real rows enter the private window, including
        replay rows. Long-range history writes are separate (replay.history_writes).
        """
        count = len(replay.positions)
        if (
            kv.shape not in ((count, 512), (replay.chunk_size, 512))
            or not kv.is_floating_point()
            or kv.device.type != "cpu"
        ):
            raise ValueError("Expected floating CPU KV [real or padded tokens, 512]")
        slot = replay.chunk.slot_id
        start, end = replay.positions.start, replay.positions.stop
        boundary = replay.max_seq_len - replay.chunk_size
        prev = self._tails.get(slot)
        # A packed split inside replay still contributes to the snapshot,
        # even when this segment masks all earlier positions for attention.
        if start == 0 or (start < replay.cached_prefix and start <= replay_start(replay.cached_prefix)):
            prev = None
        elif start == boundary and prev is not None and start < prev.end:
            prev = self._pins.get(slot)
        carry = len(replay.window_carry)
        if prev is not None and prev.end == start:
            if prev.rows.dtype != kv.dtype:
                raise ValueError("Window KV dtype changed within a request")
            rows = torch.cat((prev.rows, kv[:count]))
        elif carry:
            raise ValueError("Missing contiguous window carry")
        else:
            self.invalidate(slot)
            rows = kv[:count]
        if len(rows) < count + carry:
            raise ValueError("Incomplete window carry")

        # A final chunk pulled back to max_seq_len - chunk_size may need
        # positions evicted long before the current tail. Save them on crossing.
        if start < boundary <= end:
            stop = len(rows) - (end - boundary)
            self._pins[slot] = _Tail(boundary, rows[max(0, stop - WINDOW_SIZE) : stop].clone())
        self._tails[slot] = _Tail(end, rows[-WINDOW_SIZE:].clone())

        # Frozen window_rows uses absolute order even on replay. Mask positions
        # before this chunk's visible carry and after each query.
        query = torch.arange(start, end)[:, None]
        key = (query + 1 - WINDOW_SIZE).clamp_min(0) + torch.arange(WINDOW_SIZE)
        first = start - carry
        valid = (key >= first) & (key <= query)
        indices = (key - first).masked_fill_(~valid, 0)
        return AttentionWindow(rows[-(count + carry) :], indices, valid)

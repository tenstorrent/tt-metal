# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Live rows of a packed [1, planes, local_rows, hidden] activation."""

from dataclasses import dataclass

import ttnn


def tile_aligned_chunks(rows: int, partitions: int) -> bool:
    """Splitting a global chunk over SP or a local pack over chunks must leave complete tile rows."""
    return rows % (partitions * ttnn.TILE_SIZE) == 0


def live_chunks(chunks) -> int:
    """A ragged chunk still occupies its entire slot. Empty slots must trail the live ones."""
    live = sum(not chunk.is_empty for chunk in chunks)
    if not live or any(chunk.is_empty for chunk in chunks[:live]):
        raise ValueError("A packed forward requires a live prefix followed by empty chunks")
    return live


@dataclass(frozen=True)
class PackedLayout:
    """A full trace has no static bound. Taps can keep the full residual even with a known prefix."""

    capacity: int
    live: int
    retained: int

    @classmethod
    def for_forward(cls, capacity, *, chunks, active_chunks=None, compact=True):
        if chunks is None:
            live = capacity if active_chunks is None else active_chunks
        else:
            if len(chunks) != capacity or active_chunks is not None:
                raise ValueError("Eager packed forwards require one chunk per slot and no trace bound")
            live = live_chunks(chunks)
        if not 1 <= live <= capacity:
            raise ValueError(f"active_chunks={live} outside 1..{capacity}")
        return cls(capacity, live, live if compact else capacity)

    @property
    def compact(self):
        return self.retained < self.capacity


def activation_prefix(x: ttnn.Tensor, rows: int, *, consume: bool = False) -> ttnn.Tensor:
    """Keep the first rows of every plane. A persistent trace input must remain allocated."""
    assert 0 < rows < x.shape[2]
    prefix = ttnn.slice(x, (0, 0, 0, 0), (1, x.shape[1], rows, x.shape[-1]))
    if consume:
        ttnn.deallocate(x)
    return prefix


def pad_activation(x: ttnn.Tensor, rows: int, *, consume: bool = True) -> ttnn.Tensor:
    """Restore the fixed stride required by an MoE plan or pipeline handoff. Callers can retain ownership of x."""
    assert rows > x.shape[2]
    padded = ttnn.pad(x, [(0, 0), (0, 0), (0, rows - x.shape[2]), (0, 0)], 0.0)
    if consume:
        ttnn.deallocate(x)
    return padded

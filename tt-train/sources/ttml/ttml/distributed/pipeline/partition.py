# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class StagePartition:
    """One rank's ordered, end-exclusive block ranges and pipeline endpoints."""

    num_hidden_layers: int
    layer_ranges: tuple[tuple[int, int], ...]
    has_embedding: bool
    has_lm_head: bool

    def __post_init__(self) -> None:
        if not self.layer_ranges:
            raise ValueError("layer_ranges must be non-empty")

        prev_end = 0
        for idx, (start, end) in enumerate(self.layer_ranges):
            if not 0 <= start <= end <= self.num_hidden_layers:
                raise ValueError(f"layer range ({start}, {end}) is out of bounds for {self.num_hidden_layers} layers")
            if start < prev_end:
                raise ValueError(f"layer_ranges must be ordered and disjoint, got {self.layer_ranges}")
            prev_end = end
            if start == end and not (self.is_first_chunk(idx) or self.is_last_chunk(idx)):
                raise ValueError(f"empty chunk {idx}: only endpoints may have zero blocks")

    def is_first_chunk(self, chunk_idx: int) -> bool:
        return chunk_idx == 0 and self.has_embedding

    def is_last_chunk(self, chunk_idx: int) -> bool:
        return chunk_idx == len(self.layer_ranges) - 1 and self.has_lm_head

    @classmethod
    def resolve(
        cls,
        num_hidden_layers: int,
        layer_ranges: StagePartition | Sequence[tuple[int, int]],
        *,
        has_embedding: bool | None = None,
        has_lm_head: bool | None = None,
    ) -> StagePartition:
        """Reuse a validated partition or infer endpoint ownership for explicit ranges."""
        if isinstance(layer_ranges, cls):
            if has_embedding is not None or has_lm_head is not None:
                raise ValueError("StagePartition already specifies endpoint ownership")
            if layer_ranges.num_hidden_layers != num_hidden_layers:
                raise ValueError("StagePartition depth does not match num_hidden_layers")
            return layer_ranges

        ranges = tuple((start, end) for start, end in layer_ranges)
        if has_embedding is None:
            has_embedding = bool(ranges) and ranges[0][0] == 0 and ranges[0][1] > 0
        if has_lm_head is None:
            has_lm_head = bool(ranges) and ranges[-1][1] == num_hidden_layers and ranges[-1][0] < num_hidden_layers
        return cls(num_hidden_layers, ranges, has_embedding, has_lm_head)

    @classmethod
    def for_rank(
        cls,
        num_hidden_layers: int,
        *,
        stage_idx: int,
        num_stages: int,
        num_chunks: int = 1,
        blocks_per_chunk: Sequence[int] | None = None,
    ) -> StagePartition:
        partitions = _partition_layers(num_hidden_layers, num_stages, num_chunks, blocks_per_chunk)
        if not 0 <= stage_idx < num_stages:
            raise IndexError(f"stage_idx={stage_idx} out of range for num_stages={num_stages}")
        return partitions[stage_idx]


def split_layer_ranges(
    num_hidden_layers: int,
    num_stages: int,
    num_chunks: int = 1,
    blocks_per_chunk: Sequence[int] | None = None,
) -> list[list[tuple[int, int]]]:
    """Assign virtual stages ``0 .. num_stages * num_chunks - 1`` round-robin to physical stages.

    Virtual stage ``vs`` maps to stage ``vs % num_stages`` as chunk ``vs // num_stages``.
    When given, ``blocks_per_chunk`` sets the block count of each virtual stage in global
    order; only the first and last virtual stages may have zero blocks.
    """
    partitions = _partition_layers(num_hidden_layers, num_stages, num_chunks, blocks_per_chunk)
    return [list(partition.layer_ranges) for partition in partitions]


def _partition_layers(
    num_hidden_layers: int,
    num_stages: int,
    num_chunks: int,
    blocks_per_chunk: Sequence[int] | None,
) -> list[StagePartition]:
    if num_hidden_layers < 0:
        raise ValueError(f"num_hidden_layers must be non-negative, got {num_hidden_layers}")
    if num_stages <= 0:
        raise ValueError(f"num_stages must be positive, got {num_stages}")
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")

    num_virtual_stages = num_stages * num_chunks
    if blocks_per_chunk is not None:
        counts = list(blocks_per_chunk)
        if len(counts) != num_virtual_stages:
            raise ValueError(
                f"blocks_per_chunk has {len(counts)} entries, expected {num_virtual_stages} "
                f"(num_stages={num_stages} * num_chunks={num_chunks})"
            )
        if any(not isinstance(c, int) or isinstance(c, bool) or c < 0 for c in counts):
            raise ValueError(f"blocks_per_chunk entries must be non-negative integers, got {counts}")
        if sum(counts) != num_hidden_layers:
            raise ValueError(f"blocks_per_chunk must sum to {num_hidden_layers}, got {sum(counts)} ({counts})")
    else:
        if num_hidden_layers < num_virtual_stages:
            raise ValueError(
                f"num_hidden_layers={num_hidden_layers} is smaller than "
                f"num_stages * num_chunks={num_virtual_stages}; pass blocks_per_chunk explicitly for empty endpoints"
            )
        base, rem = divmod(num_hidden_layers, num_virtual_stages)
        counts = [base + (1 if vs < rem else 0) for vs in range(num_virtual_stages)]

    per_stage: list[list[tuple[int, int]]] = [[] for _ in range(num_stages)]
    cursor = 0
    for vs, count in enumerate(counts):
        per_stage[vs % num_stages].append((cursor, cursor + count))
        cursor += count
    return [
        StagePartition(num_hidden_layers, tuple(ranges), has_embedding=i == 0, has_lm_head=i == num_stages - 1)
        for i, ranges in enumerate(per_stage)
    ]

# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device staging shared by prefill runtimes without importing the configured runner."""

import torch

import ttnn
from models.demos.common.prefill.prefill_chunk import INVALID_SLOT, PrefillChunk


def chunk_record_words(chunk: PrefillChunk) -> torch.Tensor:
    """One 12-byte device record without a packed wire header. Empty ACK positions use INVALID_SLOT."""
    words = (INVALID_SLOT, 0, 0) if chunk.is_empty else (chunk.slot_id, chunk.actual_start, chunk.actual_end)
    return torch.tensor(words, dtype=torch.int64).reshape(1, 1, 1, 3)


def device_record(words: torch.Tensor, dev) -> ttnn.Tensor:
    return ttnn.from_torch(
        words,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.create_mesh_mapper(
            dev, ttnn.MeshMapperConfig(placements=[ttnn.PlacementReplicate(), ttnn.PlacementReplicate()])
        ),
    )


def fill_record(record: ttnn.Tensor, words: torch.Tensor) -> None:
    src = ttnn.from_torch(
        words,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ReplicateTensorToMesh(record.device()),
    )
    ttnn.copy_host_to_device_tensor(src, record)


def chunk_rows(inp: ttnn.Tensor, k: int, rows: int) -> ttnn.Tensor:
    """Chunk k's rows; dim 2 is the sequence for both token rows and activations."""
    start = [0] * len(inp.shape)
    end = list(inp.shape)
    start[2], end[2] = k * rows, (k + 1) * rows
    return ttnn.slice(inp, start, end, memory_config=ttnn.DRAM_MEMORY_CONFIG)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_move — program descriptor.

One dataflow kernel (NCRISC / NoC0) on the input's shard grid; zero CBs, no compute,
no writer (op_design.md: the copy is a self-aimed NoC read inside each core's L1).

CT args  : [shard_bytes, max_chunk_bytes]          — spec-derived, in the cache key
Common RT: [src_addr, dst_addr]                    — raw uint32 per call, never buffer bindings
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

TILE_HW = 32
L1_ALIGN = 16

# Block-extent knob (single source). None = "whole shard" (Phase 0); otherwise a byte count,
# positive multiple of L1_ALIGN. The kernel clamps it to min(MAX_CHUNK_BYTES, |d|, S).
MAX_CHUNK_BYTES = None


def shard_bytes_of(input_tensor) -> int:
    """S = tiles_per_shard * page_size (read before the release)."""
    shard_h, shard_w = input_tensor.memory_config().shard_spec.shape
    tiles_per_shard = (shard_h // TILE_HW) * (shard_w // TILE_HW)
    return tiles_per_shard * input_tensor.buffer_page_size()


def effective_max_chunk_bytes(shard_bytes: int, max_chunk_bytes=None) -> int:
    """Resolve the block-extent knob. `max_chunk_bytes=None` -> the module knob MAX_CHUNK_BYTES."""
    knob = MAX_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
    c = shard_bytes if knob is None else min(knob, shard_bytes)
    assert c > 0 and c % L1_ALIGN == 0, f"MAX_CHUNK_BYTES={c} must be a positive multiple of {L1_ALIGN}"
    return c


class CachedProgram:
    """Spec-only part of the program; the two addresses are patched on every call."""

    def __init__(self, kernel, shard_bytes, grid):
        self.kernel = kernel
        self.shard_bytes = shard_bytes
        self.grid = grid

    def descriptor(self, src_addr: int, dst_addr: int) -> ttnn.ProgramDescriptor:
        self.kernel.common_runtime_args = [src_addr, dst_addr]
        return ttnn.ProgramDescriptor(kernels=[self.kernel], semaphores=[], cbs=[])


def build_program(input_tensor) -> CachedProgram:
    # core-assignment = the shard grid (BB-17: the caller's rectangle(s), one kernel group)
    return build_program_for(shard_bytes_of(input_tensor), input_tensor.memory_config().shard_spec.grid)


def build_program_for(shard_bytes: int, grid, max_chunk_bytes=None) -> CachedProgram:
    """Spec-level builder (also used by the kernel tests to pin src/dst/d directly)."""
    assert shard_bytes > 0 and shard_bytes % L1_ALIGN == 0

    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_move_reader.cpp"),
        core_ranges=grid,
        compile_time_args=[shard_bytes, effective_max_chunk_bytes(shard_bytes, max_chunk_bytes)],
        runtime_args=ttnn.RuntimeArgs(),
        common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    return CachedProgram(kernel, shard_bytes, grid)

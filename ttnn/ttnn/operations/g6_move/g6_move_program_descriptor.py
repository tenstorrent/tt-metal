# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_move — program descriptor.

One dataflow kernel source on the input's shard grid, built once per mover: mover 0 on
NCRISC / NoC0 and (NUM_MOVERS = 2) mover 1 on BRISC / NoC1; zero CBs, no compute
(op_design.md: the copy is self-aimed NoC reads inside each core's L1).

CT args  : [shard_bytes, max_chunk_bytes, inflight_depth, num_movers, mover_id] — spec-derived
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

# Mover-count knob (single source; Refinement 1). 2 = split each core's byte range over both DM
# RISCs (NCRISC/NoC0 + BRISC/NoC1): halves for disjoint_copy, residue-mod-|d| segments for
# ordered_copy so every hazard chain stays on one RISC (no cross-RISC sync). 1 = Phase 0.
NUM_MOVERS = 2

# Hazard-chain depth knob (single source; Refinement 1). In ordered_copy each mover segment is cut
# into INFLIGHT_DEPTH sub-chunks kept in flight under rotating NoC transaction ids, retiring only
# the item whose source the next destination covers. 1 = untagged, full barrier per chunk (Phase 0
# schedule). Range [1, 15] (trids 1..m; 0 is untagged). Measured: >1 is slower on this op (each
# extra tagged sub-chunk costs ~50-60 ns of RISC issue/wait work, more than the latency it hides).
INFLIGHT_DEPTH = 1
MAX_INFLIGHT_DEPTH = 15


def effective_inflight_depth(inflight_depth=None) -> int:
    m = INFLIGHT_DEPTH if inflight_depth is None else inflight_depth
    assert 1 <= m <= MAX_INFLIGHT_DEPTH, f"INFLIGHT_DEPTH={m} must be in [1, {MAX_INFLIGHT_DEPTH}]"
    return m


def effective_num_movers(num_movers=None) -> int:
    r = NUM_MOVERS if num_movers is None else num_movers
    assert r in (1, 2), f"NUM_MOVERS={r} must be 1 or 2"
    return r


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

    def __init__(self, kernels, shard_bytes, grid):
        self.kernels = kernels
        self.shard_bytes = shard_bytes
        self.grid = grid

    def descriptor(self, src_addr: int, dst_addr: int) -> ttnn.ProgramDescriptor:
        for k in self.kernels:
            k.common_runtime_args = [src_addr, dst_addr]
        return ttnn.ProgramDescriptor(kernels=list(self.kernels), semaphores=[], cbs=[])


def build_program(input_tensor) -> CachedProgram:
    # core-assignment = the shard grid (BB-17: the caller's rectangle(s), one kernel group)
    return build_program_for(shard_bytes_of(input_tensor), input_tensor.memory_config().shard_spec.grid)


def build_program_for(
    shard_bytes: int, grid, max_chunk_bytes=None, inflight_depth=None, num_movers=None
) -> CachedProgram:
    """Spec-level builder (also used by the kernel tests to pin src/dst/d directly)."""
    assert shard_bytes > 0 and shard_bytes % L1_ALIGN == 0
    r = effective_num_movers(num_movers)
    ct_common = [
        shard_bytes,
        effective_max_chunk_bytes(shard_bytes, max_chunk_bytes),
        effective_inflight_depth(inflight_depth),
        r,
    ]
    # mover 0: NCRISC / NoC0; mover 1: BRISC / NoC1 (each RISC on its own default NoC)
    configs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_move_reader.cpp"),
            core_ranges=grid,
            compile_time_args=ct_common + [mover_id],
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0, 0],
            config=configs[mover_id],
        )
        for mover_id in range(r)
    ]
    return CachedProgram(kernels, shard_bytes, grid)

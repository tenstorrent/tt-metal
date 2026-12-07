# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_move — program descriptors.

Three plans, exactly one program per call (none when nothing moves):

* L1 same spec (`l1_self`, Phase 0 + Refinement 1, widened in Refinement 2 to every L1 placement):
  one dataflow kernel source on the cores that hold the buffer (the shard grid, or every L1 bank
  core for an interleaved buffer), built once per mover: mover 0 on NCRISC / NoC0 and
  (NUM_MOVERS = 2) mover 1 on BRISC / NoC1; zero CBs, no compute. Each core memmoves its
  per-bank region [src, src + B) -> [dst, dst + B) with self-aimed NoC reads.
    CT args  : [region_bytes, max_chunk_bytes, inflight_depth, num_movers, mover_id] — spec-derived
    Common RT: [src_addr, dst_addr]                    — raw uint32 per call, never buffer bindings
* DRAM same spec (`dram_stage`, Refinement 2): every DRAM bank's region is memmoved through an
  L1 staging ring by a reader (NCRISC) / writer (BRISC) pair; MOVERS_PER_BANK_MAX cores per bank
  each own one residue slice (same hazard walk as l1_self, kernels/g6_move_walk.hpp).
* memory_config change (`relayout`, Refinement 2): output page p <- input page p through two
  TensorAccessors, pages split over the worker grid; streaming through a CB ring when source and
  destination storage cannot overlap, two-phase (read all, global semaphore barrier, write all)
  when they can.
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

    def __init__(self, kernels, shard_bytes, grid, cbs=None, semaphores=None, common_args=None):
        self.kernels = kernels
        self.shard_bytes = shard_bytes  # per-bank region bytes B (the old name is kept for tests)
        self.grid = grid
        self.cbs = cbs or []
        self.semaphores = semaphores or []
        # per kernel: callable (src, dst) -> common RT args; default [src, dst]
        self.common_args = common_args or [lambda s, d: [s, d]] * len(kernels)

    def descriptor(self, src_addr: int, dst_addr: int) -> ttnn.ProgramDescriptor:
        for k, f in zip(self.kernels, self.common_args):
            k.common_runtime_args = f(src_addr, dst_addr)
        return ttnn.ProgramDescriptor(kernels=list(self.kernels), semaphores=list(self.semaphores), cbs=list(self.cbs))


def build_program(input_tensor) -> CachedProgram:
    # core-assignment = the shard grid (BB-17: the caller's rectangle(s), one kernel group)
    return build_program_for(shard_bytes_of(input_tensor), input_tensor.memory_config().shard_spec.grid)


# ---------------------------------------------------------------------------------------------
# Refinement 2: every placement
# ---------------------------------------------------------------------------------------------

DRAM_ALIGN_FALLBACK = 64

# dram_stage knobs (single source each; all CT args -> part of the Python cache key via
# dram_knobs()).
STAGE_SLOT_BYTES = 16384  # bytes per staging slot (largest single NoC transfer of a walk item)
STAGE_DEPTH = 4  # slots in the L1 ring between reader and writer
MIN_SEG_BYTES = 8192  # smallest residue slice worth its own core
MOVERS_PER_BANK_MAX = 13  # cores per DRAM bank (8 banks x 13 = 104 of the 110 workers)

# relayout knobs
RELAYOUT_BLOCK_PAGES = 8  # pages per CB block (streaming)
RELAYOUT_DEPTH = 2  # blocks in the ring (streaming)
CB_STAGE = 0
SEM_ARRIVE = 0
SEM_RELEASE = 1


def dram_knobs():
    return (STAGE_SLOT_BYTES, STAGE_DEPTH, MIN_SEG_BYTES, MOVERS_PER_BANK_MAX)


def relayout_knobs():
    return (RELAYOUT_BLOCK_PAGES, RELAYOUT_DEPTH)


def num_banks(device, buffer_type) -> int:
    return ttnn.get_memory_view(device, buffer_type).num_banks


def alignment(buffer_type) -> int:
    if buffer_type == ttnn.BufferType.DRAM:
        return ttnn.get_dram_alignment() if hasattr(ttnn, "get_dram_alignment") else DRAM_ALIGN_FALLBACK
    return ttnn.get_l1_alignment()


def region_bytes(spec, device) -> int:
    """B: bytes of the buffer in each bank (identical in every bank: lockstep allocation)."""
    bt = spec.memory_config.buffer_type
    return spec.compute_consumed_memory_bytes_per_bank(alignment(bt), num_banks(device, bt))


def worker_grid(device):
    g = device.compute_with_storage_grid_size()
    return g, ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})


def l1_bank_grid(input_tensor):
    """Cores holding the L1 buffer: the shard grid, or every L1 bank core when interleaved."""
    mc = input_tensor.memory_config()
    if mc.is_sharded():
        if mc.shard_spec is not None:
            return mc.shard_spec.grid
        return mc.nd_shard_spec.grid
    device = input_tensor.device()
    g, grid = worker_grid(device)
    nb = num_banks(device, ttnn.BufferType.L1)
    if nb != g.x * g.y:
        raise RuntimeError(f"g6_move: {nb} L1 banks on a {g.x}x{g.y} worker grid (one bank per worker core expected)")
    return grid


def build_l1_program(input_tensor) -> CachedProgram:
    return build_program_for(region_bytes(input_tensor.spec, input_tensor.device()), l1_bank_grid(input_tensor))


def _cores_row_wise(g, count):
    return [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(count)]


def _core_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def build_dram_program(input_tensor) -> CachedProgram:
    device = input_tensor.device()
    B = region_bytes(input_tensor.spec, device)
    align = alignment(ttnn.BufferType.DRAM)
    nbanks = num_banks(device, ttnn.BufferType.DRAM)
    g, _ = worker_grid(device)
    assert STAGE_SLOT_BYTES % align == 0 and MIN_SEG_BYTES % align == 0
    # movers per bank: as many slices of >= MIN_SEG_BYTES as B holds, capped by the grid
    per_bank = max(1, min(MOVERS_PER_BANK_MAX, (g.x * g.y) // nbanks, B // MIN_SEG_BYTES))
    cores = _cores_row_wise(g, nbanks * per_bank)
    grid = _core_set(cores)
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i % nbanks, i // nbanks]  # bank, slice index (neighbouring cores -> different banks)
    ct = [B, align, per_bank, MIN_SEG_BYTES, STAGE_SLOT_BYTES, CB_STAGE]
    cb = ttnn.CBDescriptor(
        total_size=STAGE_DEPTH * STAGE_SLOT_BYTES,
        core_ranges=grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_STAGE, data_format=ttnn.bfloat16, page_size=STAGE_SLOT_BYTES)
        ],
    )
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            core_ranges=grid,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=[0, 0],
            config=cfg,
        )
        for name, cfg in (
            ("g6_move_dram_reader.cpp", ttnn.ReaderConfigDescriptor()),
            ("g6_move_dram_writer.cpp", ttnn.WriterConfigDescriptor()),
        )
    ]
    return CachedProgram(kernels, B, grid, cbs=[cb])


def l1_cb_base(device) -> int:
    from ttnn._ttnn import reports

    return reports.get_device_info(device).address_at_first_l1_cb_buffer


def _round_up(x, a):
    return (x + a - 1) // a * a


def accessor_ct_args(tensor):
    a = ttnn.TensorAccessorArgs(tensor)
    assert len(list(a.get_common_runtime_args())) == 0, "g6_move: accessor args must be compile-time only"
    return list(a.get_compile_time_args())


def relayout_source_info(input_tensor):
    """Everything the relayout plan needs from the input; taken before the release."""
    return {
        "page": input_tensor.buffer_page_size(),
        "num_pages": input_tensor.buffer_num_pages(),
        "src_ct": accessor_ct_args(input_tensor),
    }


def build_relayout_program(src_info, out_tensor, two_phase: bool) -> CachedProgram:
    """out page p <- in page p. The caller checks `cb_bytes` against the released L1 source."""
    device = out_tensor.device()
    page = src_info["page"]
    num_pages = src_info["num_pages"]
    assert out_tensor.buffer_page_size() == page and out_tensor.buffer_num_pages() == num_pages
    g, _ = worker_grid(device)
    ncores = max(1, min(num_pages, g.x * g.y))
    cores = _cores_row_wise(g, ncores)
    grid = _core_set(cores)
    per = [num_pages // ncores + (1 if i < num_pages % ncores else 0) for i in range(ncores)]
    stride = _round_up(page, max(alignment(ttnn.BufferType.DRAM), ttnn.get_l1_alignment()))
    if two_phase:
        block = max(per)
        cb_pages = block
    else:
        block = RELAYOUT_BLOCK_PAGES
        cb_pages = RELAYOUT_BLOCK_PAGES * RELAYOUT_DEPTH
    cb_bytes = cb_pages * stride
    phys = [device.worker_core_from_logical_core(c) for c in cores]
    coord = phys[0]
    rd_rt = ttnn.RuntimeArgs()
    wr_rt = ttnn.RuntimeArgs()
    start = 0
    for i, c in enumerate(cores):
        rd_rt[c.x][c.y] = [start, per[i], coord.x, coord.y]
        w = [start, per[i], 1 if i == 0 else 0]
        if i == 0 and two_phase:
            w += [ncores] + [v for p in phys for v in (p.x, p.y)]
        wr_rt[c.x][c.y] = w
        start += per[i]
    rd_ct = [CB_STAGE, block, int(two_phase), page, stride, SEM_ARRIVE] + src_info["src_ct"]
    wr_ct = [CB_STAGE, block, int(two_phase), page, stride, SEM_ARRIVE, SEM_RELEASE] + accessor_ct_args(out_tensor)
    cb = ttnn.CBDescriptor(
        total_size=cb_bytes,
        core_ranges=grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_STAGE, data_format=ttnn.bfloat16, page_size=stride)
        ],
    )
    sems = []
    if two_phase:
        sems = [
            ttnn.SemaphoreDescriptor(id=SEM_ARRIVE, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_RELEASE, core_ranges=grid, initial_value=0),
        ]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_move_relayout_reader.cpp"),
            core_ranges=grid,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            common_runtime_args=[0],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "g6_move_relayout_writer.cpp"),
            core_ranges=grid,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    program = CachedProgram(
        kernels, None, grid, cbs=[cb], semaphores=sems, common_args=[lambda s, d: [s], lambda s, d: [d]]
    )
    program.cb_bytes = cb_bytes
    return program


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

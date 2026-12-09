# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_move — program descriptors.

Three plans, exactly one program per call (none when nothing moves):

* L1 same spec (`l1_self`, Phase 0 + Refinement 1, widened in Refinement 2 to every L1 placement):
  one dataflow kernel source on the cores that hold the buffer (the shard grid, or every L1 bank
  core for an interleaved buffer), built once per mover: mover 0 on NCRISC / NoC0 and
  (NUM_MOVERS = 2) mover 1 on BRISC / NoC1; zero CBs, no compute. Each core memmoves its
  per-bank region [src, src + B) -> [dst, dst + B) with self-aimed NoC writes (Perf 1: write + writes_flushed per overlapping chunk).
    CT args  : [region_bytes, max_chunk_bytes, num_movers, mover_id] — spec-derived
    Common RT: [src_addr, dst_addr]                    — raw uint32 per call, never buffer bindings
* DRAM same spec (`dram_stage`, Refinement 2): every DRAM bank's region is memmoved through an
  L1 staging ring by a reader (NCRISC) / writer (BRISC) pair; MOVERS_PER_BANK_MAX cores per bank
  each own one residue slice (same hazard walk as l1_self, kernels/gen_move_walk.hpp).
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

# Profiler-zone knob (single source; Refinement 2). True compiles the BB-21 zones (plan / copy /
# every wait) into every kernel (define G6_MOVE_ZONES); False (production) leaves them out — on a
# ~300 ns per-core kernel the zones are a measurable share of the device time.
PROFILE_ZONES = False


def zone_defines():
    return [("G6_MOVE_ZONES", "1")] if PROFILE_ZONES else []


def effective_num_movers(num_movers=None) -> int:
    r = NUM_MOVERS if num_movers is None else num_movers
    assert r in (1, 2), f"NUM_MOVERS={r} must be 1 or 2"
    return r


def effective_max_chunk_bytes(shard_bytes: int, max_chunk_bytes=None) -> int:
    """Resolve the block-extent knob. `max_chunk_bytes=None` -> the module knob MAX_CHUNK_BYTES."""
    knob = MAX_CHUNK_BYTES if max_chunk_bytes is None else max_chunk_bytes
    c = shard_bytes if knob is None else min(knob, shard_bytes)
    assert c > 0 and c % L1_ALIGN == 0, f"MAX_CHUNK_BYTES={c} must be a positive multiple of {L1_ALIGN}"
    return c


class CachedProgram:
    """Spec-only part of the program; the two addresses are patched on every call.

    Perf 1 (host fast path): the ProgramDescriptor is built once, its `custom_program_hash` set to
    the structural hash generic_op would otherwise walk on every call (runtime-arg values are not
    part of it), and `descriptor(src, dst)` patches the common runtime args IN PLACE and returns
    that same object. Callers must dispatch it before asking for the next one."""

    def __init__(self, kernels, shard_bytes, grid, cbs=None, semaphores=None, common_args=None):
        self.kernels = kernels
        self.shard_bytes = shard_bytes  # per-bank region bytes B (the old name is kept for tests)
        self.grid = grid
        self.cbs = cbs or []
        self.semaphores = semaphores or []
        # per kernel: callable (src, dst) -> common RT args; None = the default [src, dst]
        self.common_args = common_args
        self._desc = None
        self._mesh = None
        self._patch = None
        self._src = self._dst = None  # the addresses last patched into _desc

    def _bind(self, desc):
        """Point the patcher at `desc`'s common runtime args (references into desc, not copies)."""
        handles = [k.common_runtime_args for k in desc.kernels]
        if self.common_args is None:

            def patch(src, dst):
                for h in handles:
                    h[0] = src
                    h[1] = dst

        else:
            pairs = list(zip(handles, self.common_args))

            def patch(src, dst):
                for h, f in pairs:
                    for i, v in enumerate(f(src, dst)):
                        h[i] = v

        self._desc, self._patch = desc, patch
        self._src = self._dst = None

    def _build(self):
        desc = ttnn.ProgramDescriptor(kernels=list(self.kernels), semaphores=list(self.semaphores), cbs=list(self.cbs))
        desc.custom_program_hash = ttnn.compute_program_descriptor_hash(desc)
        self._bind(desc)

    def descriptor(self, src_addr: int, dst_addr: int) -> ttnn.ProgramDescriptor:
        # Perf 2: _desc is only ever written by _patch, so when the allocator hands back the same
        # address pair (the steady state of a repeated call) the args already hold it.
        if self._desc is None:
            self._build()
        if src_addr != self._src or dst_addr != self._dst:
            self._patch(src_addr, dst_addr)
            self._src, self._dst = src_addr, dst_addr
        return self._desc

    def mesh_descriptor(self, src_addr: int, dst_addr: int, device) -> ttnn.MeshProgramDescriptor:
        """Perf 2: the op's dispatch form. generic_op's ProgramDescriptor overload copies the
        descriptor into a fresh MeshProgramDescriptor on every call (measured 2-3 us); this one is
        built once, and the patcher is re-pointed at the copy inside it, so descriptor() and this
        share one patched descriptor."""
        mesh = self._mesh
        if mesh is None:
            if self._desc is None:
                self._build()
            mesh = ttnn.MeshProgramDescriptor()
            mesh[ttnn.MeshCoordinateRange(device.shape)] = self._desc  # the one copy
            _, inner = next(iter(mesh))  # reference_internal: the descriptor inside `mesh`
            self._bind(inner)
            self._mesh = mesh
        self.descriptor(src_addr, dst_addr)
        return mesh


# ---------------------------------------------------------------------------------------------
# Refinement 2: every placement
# ---------------------------------------------------------------------------------------------

DRAM_ALIGN_FALLBACK = 64

# staged-move knobs (dram_stage / l1_stage; single source each; all CT args or host choices ->
# part of the Python cache key via dram_knobs()).
STAGE_SLOT_BYTES = 16384  # bytes per staging slot = largest item of a sequential (one mover per bank) walk
RESIDUE_CHUNK_BYTES = 4096  # largest item of a residue-slice walk (several movers per bank)
STAGE_DEPTH = 4  # slots in the L1 ring between reader and writer
STAGE_READ_BATCH = 2  # slots the reader fills per read barrier (divides STAGE_DEPTH)
MIN_SEG_BYTES = 4096  # smallest residue slice worth its own core
MOVERS_PER_BANK_MAX = 13  # cores per DRAM bank (8 banks x 13 = 104 of the 110 workers)
STAGE_MIN_CHAIN = 4  # L1: stage (instead of self-move) when B / |d| >= this
DRAM_LOCAL_CORES = 0  # 1: each DRAM bank's movers are its nearest worker cores (measured 3-27 % slower: congestion at the DRAM columns); 0: row-wise interleave

# relayout modes (CT arg TWO_PHASE)
RELAYOUT_STREAM = 0  # source and destination storage cannot overlap
RELAYOUT_TWO_PHASE = 1  # may overlap: read all, global barrier, write all
RELAYOUT_STASH = 2  # may overlap, L1-interleaved source: stash own bank region, barrier, stream

# relayout knobs
RELAYOUT_BLOCK_PAGES = 8  # pages per CB block (streaming)
RELAYOUT_DEPTH = 2  # blocks in the ring (streaming)
RELAYOUT_STRIDED = 1  # 1: core i moves pages i, i + n, ... (spreads every core over all destinations); 0: contiguous
CB_STAGE = 0
CB_STASH = 1
SEM_ARRIVE = 0
SEM_RELEASE = 1


def dram_knobs():
    return (
        PROFILE_ZONES,
        STAGE_SLOT_BYTES,
        RESIDUE_CHUNK_BYTES,
        STAGE_DEPTH,
        STAGE_READ_BATCH,
        MIN_SEG_BYTES,
        MOVERS_PER_BANK_MAX,
        STAGE_MIN_CHAIN,
        DRAM_LOCAL_CORES,
    )


def relayout_knobs():
    return (RELAYOUT_BLOCK_PAGES, RELAYOUT_DEPTH, RELAYOUT_STRIDED)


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
        raise RuntimeError(f"gen_move: {nb} L1 banks on a {g.x}x{g.y} worker grid (one bank per worker core expected)")
    return grid


def build_l1_program(input_tensor) -> CachedProgram:
    return build_program_for(region_bytes(input_tensor.spec, input_tensor.device()), l1_bank_grid(input_tensor))


def _cores_row_wise(g, count):
    return [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(count)]


def _core_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def build_stage_program(input_tensor) -> CachedProgram:
    """Staged memmove (reader -> L1 ring -> writer) of every bank's region.
    DRAM: MOVERS_PER_BANK cores per DRAM bank, each one residue slice (or, alone, the whole region).
    L1: every core holding the buffer moves its own L1 bank, alone (sequential walk)."""
    device = input_tensor.device()
    bt = input_tensor.memory_config().buffer_type
    is_dram = bt == ttnn.BufferType.DRAM
    B = region_bytes(input_tensor.spec, device)
    align = alignment(bt)
    assert STAGE_SLOT_BYTES % align == 0 and MIN_SEG_BYTES % align == 0 and RESIDUE_CHUNK_BYTES % align == 0
    assert RESIDUE_CHUNK_BYTES <= STAGE_SLOT_BYTES
    assert STAGE_DEPTH % STAGE_READ_BATCH == 0, "read batches must tile the ring"
    rt = ttnn.RuntimeArgs()
    if is_dram:
        nbanks = num_banks(device, bt)
        g, _ = worker_grid(device)
        # movers per bank: as many slices of >= MIN_SEG_BYTES as B holds, capped by the grid
        per_bank = max(1, min(MOVERS_PER_BANK_MAX, (g.x * g.y) // nbanks, B // MIN_SEG_BYTES))
        assignment = _dram_mover_cores(device, g, nbanks, per_bank)
        grid = _core_set([c for c, _, _ in assignment])
        for c, bank, sl in assignment:
            rt[c.x][c.y] = [bank, sl]
    else:
        per_bank = 1
        grid = l1_bank_grid(input_tensor)
        for cr in grid.ranges():
            for y in range(cr.start.y, cr.end.y + 1):
                for x in range(cr.start.x, cr.end.x + 1):
                    rt[x][y] = [0, 0]  # own bank, the only slice
    ct = [B, align, per_bank, MIN_SEG_BYTES, STAGE_SLOT_BYTES, CB_STAGE, int(is_dram), STAGE_READ_BATCH]
    ct += [RESIDUE_CHUNK_BYTES]
    cb_bytes = STAGE_DEPTH * STAGE_SLOT_BYTES
    cb = ttnn.CBDescriptor(
        total_size=cb_bytes,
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
            defines=zone_defines(),
        )
        for name, cfg in (
            ("gen_move_stage_reader.cpp", ttnn.ReaderConfigDescriptor()),
            ("gen_move_stage_writer.cpp", ttnn.WriterConfigDescriptor()),
        )
    ]
    program = CachedProgram(kernels, B, grid, cbs=[cb])
    program.cb_bytes = cb_bytes
    return program


def _dram_mover_cores(device, g, nbanks, per_bank):
    """[(core, bank, slice)] with per_bank cores per DRAM bank."""
    if not DRAM_LOCAL_CORES:
        cores = _cores_row_wise(g, nbanks * per_bank)
        return [(c, i % nbanks, i // nbanks) for i, c in enumerate(cores)]
    anchors = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    pairs = sorted(
        (abs(x - a.x) + abs(y - a.y), b, x, y)
        for b, a in enumerate(anchors[:nbanks])
        for y in range(g.y)
        for x in range(g.x)
    )
    taken, count, out = set(), [0] * nbanks, []
    for _, b, x, y in pairs:  # greedy: nearest free core to a bank that still needs one
        if (x, y) in taken or count[b] == per_bank:
            continue
        taken.add((x, y))
        out.append((ttnn.CoreCoord(x, y), b, count[b]))
        count[b] += 1
    assert all(n == per_bank for n in count)
    return out


def l1_stage_wins(region: int, d: int) -> bool:
    """l1_stage beats l1_self when the self-move chain is long: B / |d| >= STAGE_MIN_CHAIN."""
    return d != 0 and abs(d) < region and region >= STAGE_MIN_CHAIN * abs(d)


def l1_cb_base(device) -> int:
    from ttnn._ttnn import reports

    return reports.get_device_info(device).address_at_first_l1_cb_buffer


def _round_up(x, a):
    return (x + a - 1) // a * a


def accessor_ct_args(tensor):
    a = ttnn.TensorAccessorArgs(tensor)
    assert len(list(a.get_common_runtime_args())) == 0, "gen_move: accessor args must be compile-time only"
    return list(a.get_compile_time_args())


def relayout_source_info(input_tensor):
    """Everything the relayout plan needs from the input; taken before the release."""
    mc = input_tensor.memory_config()
    return {
        "page": input_tensor.buffer_page_size(),
        "num_pages": input_tensor.buffer_num_pages(),
        "src_ct": accessor_ct_args(input_tensor),
        "region": region_bytes(input_tensor.spec, input_tensor.device()),
        # stash mode needs one L1 bank per worker core holding the whole source
        "stashable": mc.buffer_type == ttnn.BufferType.L1 and not mc.is_sharded(),
    }


def relayout_mode(src_info, overlap: bool) -> int:
    if not overlap:
        return RELAYOUT_STREAM
    return RELAYOUT_STASH if src_info["stashable"] else RELAYOUT_TWO_PHASE


def build_relayout_program(src_info, out_tensor, mode: int) -> CachedProgram:
    """out page p <- in page p. The caller checks `cb_bytes` against the released L1 source."""
    device = out_tensor.device()
    page = src_info["page"]
    num_pages = src_info["num_pages"]
    assert out_tensor.buffer_page_size() == page and out_tensor.buffer_num_pages() == num_pages
    g, _ = worker_grid(device)
    if mode == RELAYOUT_STASH:
        ncores = g.x * g.y  # every L1 bank core stashes its own region
    else:
        ncores = max(1, min(num_pages, g.x * g.y))
    cores = _cores_row_wise(g, ncores)
    grid = _core_set(cores)
    per = [num_pages // ncores + (1 if i < num_pages % ncores else 0) for i in range(ncores)]
    stride = _round_up(page, max(alignment(ttnn.BufferType.DRAM), ttnn.get_l1_alignment()))
    if mode == RELAYOUT_TWO_PHASE:
        block = max(per)
        cb_pages = block
    else:
        block = RELAYOUT_BLOCK_PAGES
        cb_pages = RELAYOUT_BLOCK_PAGES * RELAYOUT_DEPTH
    cb_bytes = cb_pages * stride
    stash_bytes = src_info["region"] if mode == RELAYOUT_STASH else 0
    phys = [device.worker_core_from_logical_core(c) for c in cores]
    coord = phys[0]
    rect = [phys[0].x, phys[0].y, phys[-1].x, phys[-1].y]  # stash grid = the full worker rectangle
    rd_rt = ttnn.RuntimeArgs()
    wr_rt = ttnn.RuntimeArgs()
    start = 0
    for i, c in enumerate(cores):
        if RELAYOUT_STRIDED:
            start = i
        r = [start, per[i], coord.x, coord.y]
        if mode == RELAYOUT_STASH:
            r += [1 if i == 0 else 0, ncores] + rect
        rd_rt[c.x][c.y] = r
        w = [start, per[i], 1 if i == 0 else 0]
        if i == 0 and mode == RELAYOUT_TWO_PHASE:
            w += [ncores] + [v for p in phys for v in (p.x, p.y)]
        wr_rt[c.x][c.y] = w
        start += per[i]
    page_stride = ncores if RELAYOUT_STRIDED else 1
    rd_ct = [CB_STAGE, block, mode, page, stride, SEM_ARRIVE, SEM_RELEASE, CB_STASH, stash_bytes]
    rd_ct += src_info["src_ct"]
    wr_ct = [CB_STAGE, block, mode, page, stride, SEM_ARRIVE, SEM_RELEASE] + accessor_ct_args(out_tensor)
    cbs = [
        ttnn.CBDescriptor(
            total_size=cb_bytes,
            core_ranges=grid,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB_STAGE, data_format=ttnn.bfloat16, page_size=stride)
            ],
        )
    ]
    if stash_bytes:
        stash_total = _round_up(stash_bytes, 16)
        cbs.append(
            ttnn.CBDescriptor(
                total_size=stash_total,
                core_ranges=grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_STASH, data_format=ttnn.bfloat16, page_size=stash_total)
                ],
            )
        )
        cb_bytes += stash_total
    sems = []
    if mode != RELAYOUT_STREAM:
        sems = [
            ttnn.SemaphoreDescriptor(id=SEM_ARRIVE, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_RELEASE, core_ranges=grid, initial_value=0),
        ]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_move_relayout_reader.cpp"),
            core_ranges=grid,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            common_runtime_args=[0, 0],
            config=ttnn.ReaderConfigDescriptor(),
            defines=zone_defines(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_move_relayout_writer.cpp"),
            core_ranges=grid,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            common_runtime_args=[0, 0],
            config=ttnn.WriterConfigDescriptor(),
            defines=zone_defines(),
        ),
    ]
    program = CachedProgram(
        kernels,
        None,
        grid,
        cbs=cbs,
        semaphores=sems,
        common_args=[lambda s, d: [s, page_stride], lambda s, d: [d, page_stride]],
    )
    program.cb_bytes = cb_bytes
    return program


def build_program_for(shard_bytes: int, grid, max_chunk_bytes=None, num_movers=None) -> CachedProgram:
    """Spec-level builder (also used by the kernel tests to pin src/dst/d directly)."""
    assert shard_bytes > 0 and shard_bytes % L1_ALIGN == 0
    r = effective_num_movers(num_movers)
    ct_common = [
        shard_bytes,
        effective_max_chunk_bytes(shard_bytes, max_chunk_bytes),
        r,
    ]
    # mover 0: NCRISC / NoC0; mover 1: BRISC / NoC1 (each RISC on its own default NoC)
    configs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "gen_move_reader.cpp"),
            core_ranges=grid,
            compile_time_args=ct_common + [mover_id],
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0, 0],
            config=configs[mover_id],
            defines=zone_defines(),
        )
        for mover_id in range(r)
    ]
    return CachedProgram(kernels, shard_bytes, grid)


PULL_BARRIER_PAGES = 0  # pull: reads issued per read barrier; 0 = one barrier at the end (measured best)
PULL_MAX_SHARD_CORES = 32  # pull only into outputs on at most this many cores (wider grids: push wins)


def pull_knobs():
    return (PULL_BARRIER_PAGES, PULL_MAX_SHARD_CORES)


def pull_wins(out_mc) -> bool:
    if out_mc.buffer_type != ttnn.BufferType.L1 or not out_mc.is_sharded():
        return False
    grid = out_mc.shard_spec.grid if out_mc.shard_spec is not None else out_mc.nd_shard_spec.grid
    return grid.num_cores() <= PULL_MAX_SHARD_CORES


def build_pull_program(src_info, out_tensor, stash: bool) -> CachedProgram:
    """Relayout into an L1-sharded output, pulled by the output's shard cores (no write traffic).
    stash: the L1-interleaved source may be overwritten -> every bank core stashes it first."""
    device = out_tensor.device()
    page = src_info["page"]
    assert out_tensor.buffer_page_size() == page and out_tensor.buffer_num_pages() == src_info["num_pages"]
    out_mc = out_tensor.memory_config()
    shard_grid = out_mc.shard_spec.grid if out_mc.shard_spec is not None else out_mc.nd_shard_spec.grid
    shard_cores = set()
    for cr in shard_grid.ranges():
        for y in range(cr.start.y, cr.end.y + 1):
            for x in range(cr.start.x, cr.end.x + 1):
                shard_cores.add((x, y))
    g, full = worker_grid(device)
    if stash:
        cores = _cores_row_wise(g, g.x * g.y)  # every L1 bank core stashes its own region
        grid = full
    else:
        cores = [ttnn.CoreCoord(x, y) for (x, y) in sorted(shard_cores, key=lambda c: (c[1], c[0]))]
        grid = shard_grid
    phys0 = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    physn = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))
    coord = device.worker_core_from_logical_core(cores[0])
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        r = [1 if (c.x, c.y) in shard_cores else 0, coord.x, coord.y]
        if stash:
            r += [1 if i == 0 else 0, len(cores), phys0.x, phys0.y, physn.x, physn.y]
        rt[c.x][c.y] = r
    stash_bytes = _round_up(src_info["region"], 16) if stash else 0
    ct = [int(stash), page, SEM_ARRIVE, SEM_RELEASE, CB_STASH, stash_bytes, PULL_BARRIER_PAGES]
    ct += src_info["src_ct"] + accessor_ct_args(out_tensor)
    cbs, sems = [], []
    if stash:
        cbs = [
            ttnn.CBDescriptor(
                total_size=stash_bytes,
                core_ranges=grid,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_STASH, data_format=ttnn.bfloat16, page_size=stash_bytes)
                ],
            )
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=SEM_ARRIVE, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=SEM_RELEASE, core_ranges=grid, initial_value=0),
        ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "gen_move_relayout_pull.cpp"),
        core_ranges=grid,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
        defines=zone_defines(),
    )
    program = CachedProgram([kernel], None, grid, cbs=cbs, semaphores=sems)
    program.cb_bytes = stash_bytes
    return program

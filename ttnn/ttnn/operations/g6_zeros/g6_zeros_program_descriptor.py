# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_zeros — plan + ProgramDescriptor (regime R1: bank-affine coalesced zero runs).

Every knob of the Blocking Model is a single-source parameter here:
  * ``cores_per_bank`` — how many cores split one DRAM bank's bank-rows (grid-sync lamp)
  * ``banks_per_core`` — how many banks' whole runs one core writes (the inverse split, for an output with
    many banks: L1 interleaved has one bank per worker core, so one writer per bank is 110 writers). A core
    then writes ``banks_per_core`` runs, one per bank; ``cores_per_bank`` is 1 whenever this is above 1
  * ``burst_pages``    — pages per NoC write; sizes the zero source (burst lamp). A page wider than
    ``MAX_WRITE_BURST_BYTES`` (a wide ROW_MAJOR row) writes in cap-sized byte bursts instead
  * ``MAX_WRITE_BURST_BYTES`` — the cap ``burst_pages`` is derived from
  * ``placement``      — which grid core serves which (bank, slot): ``"row_major"`` (ordinal k ->
    k-th core in row-major order) or ``"bank_near"`` (each bank's cores are the free cores nearest
    that bank's NoC-optimal worker, ``get_optimal_dram_bank_to_logical_worker_assignment``)
Per-core ``(first_page, run_pages)`` and the core ranges are derived from them.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

# Blackhole NOC_MAX_BURST_SIZE: the widest single NoC write one zero source of <= 16 KiB feeds.
MAX_WRITE_BURST_BYTES = 16384

CB_ZERO_SOURCE = 0  # L1 scratch holding burst_pages * aps zero bytes; source of every NoC write


@dataclass(frozen=True)
class G6ZerosPlan:
    num_pages: int  # N
    aligned_page_size: int  # aps
    num_banks: int  # B
    grid_x: int
    grid_y: int
    cores_per_bank: int
    burst_pages: int
    placement: str
    cores: tuple  # cores[k] = (x, y) of core ordinal k; the single source of the bank -> core map
    banks_per_core: int = 1

    @property
    def num_cores(self) -> int:
        if self.banks_per_core > 1:
            return -(-self.num_banks // self.banks_per_core)
        return self.num_banks * self.cores_per_bank

    @property
    def burst_bytes(self) -> int:
        """Bytes per NoC write (= the zero source): burst_pages whole pages, or the cap when one
        page is wider than the cap (a wide ROW_MAJOR row; the run is contiguous, so bytes split freely)."""
        if self.aligned_page_size > MAX_WRITE_BURST_BYTES:
            return MAX_WRITE_BURST_BYTES
        return self.burst_pages * self.aligned_page_size

    @property
    def zero_source_bytes(self) -> int:
        return self.burst_bytes

    def key(self):
        return (
            self.num_pages,
            self.aligned_page_size,
            self.num_banks,
            self.grid_x,
            self.grid_y,
            self.cores_per_bank,
            self.burst_pages,
            self.placement,
            self.cores,
            self.banks_per_core,
        )

    def core_coord(self, k: int) -> ttnn.CoreCoord:
        """Core of ordinal k (serves bank k % B, slot k // B; banks k*bpc .. k*bpc+bpc-1 when banks_per_core > 1)."""
        x, y = self.cores[k]
        return ttnn.CoreCoord(x, y)

    def _bank_run(self, b: int, s: int):
        """(first_page, run_pages) of slot s of bank b: a contiguous share of that bank's bank-rows."""
        B, cpb, N = self.num_banks, self.cores_per_bank, self.num_pages
        n_b = (N - b + B - 1) // B if b < N else 0
        q, rem = divmod(n_b, cpb)
        run_pages = q + (1 if s < rem else 0)
        row_start = s * q + min(s, rem)
        return row_start * B + b, run_pages

    def core_runs(self):
        """Yield (ordinal, runs) for every used core; runs is banks_per_core (first_page, run_pages) pairs
        (a bank past B pads as (0, 0))."""
        B, bpc = self.num_banks, self.banks_per_core
        for k in range(self.num_cores):
            if bpc == 1:
                yield k, (self._bank_run(k % B, k // B),)
            else:
                yield k, tuple(self._bank_run(b, 0) if b < B else (0, 0) for b in range(k * bpc, k * bpc + bpc))

    @property
    def runs_per_core(self) -> int:
        return self.banks_per_core

    is_sharded = False

    def core_range_set(self) -> ttnn.CoreRangeSet:
        return _core_range_set(self.cores)


def _core_range_set(cores) -> ttnn.CoreRangeSet:
    """Used cores, merged into maximal horizontal runs per grid row (few rectangular ranges)."""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    ranges = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        lo = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(lo, y), ttnn.CoreCoord(prev, y)))
            if x is not None:
                lo = prev = x
    return ttnn.CoreRangeSet(ranges)


@dataclass(frozen=True)
class G6ZerosShardedPlan:
    """Sharded output (height / width / block, L1 or DRAM). A shard is one contiguous byte range of its bank
    (pages_per_shard * aps, the partial edge shard included: every bank holds whole shards), so it is ONE run
    (first_page_of_shard, pages_per_shard) of the same R1 writer, addressed through the sharded TensorAccessor.
    Shard s is written by writer core s % num_cores; for L1 the writers are the shard grid's own cores in
    shard order, so each core zeroes its own shard (a local loopback write)."""

    num_pages: int  # N (buffer pages)
    aligned_page_size: int  # aps
    shard_first_pages: tuple  # first tensor page id of every shard, shard order
    pages_per_shard: int
    cores: tuple  # writer cores, (x, y)
    burst_pages: int

    num_banks = 0  # unused by the sharded kernel branch
    is_sharded = True

    @property
    def num_cores(self) -> int:
        return len(self.cores)

    @property
    def runs_per_core(self) -> int:
        return -(-len(self.shard_first_pages) // self.num_cores)

    @property
    def burst_bytes(self) -> int:
        if self.aligned_page_size > MAX_WRITE_BURST_BYTES:
            return MAX_WRITE_BURST_BYTES
        return min(self.burst_pages, self.pages_per_shard) * self.aligned_page_size

    @property
    def zero_source_bytes(self) -> int:
        return self.burst_bytes

    def key(self):
        return (
            "sharded",
            self.num_pages,
            self.aligned_page_size,
            self.shard_first_pages,
            self.pages_per_shard,
            self.cores,
            self.burst_pages,
        )

    def core_coord(self, k: int) -> ttnn.CoreCoord:
        x, y = self.cores[k]
        return ttnn.CoreCoord(x, y)

    def core_runs(self):
        n, S = self.num_cores, len(self.shard_first_pages)
        for k in range(n):
            runs = [(self.shard_first_pages[s], self.pages_per_shard) for s in range(k, S, n)]
            runs += [(0, 0)] * (self.runs_per_core - len(runs))
            yield k, tuple(runs)

    def core_range_set(self) -> ttnn.CoreRangeSet:
        return _core_range_set(self.cores)


# Runtime args per core are 2 per run; keep well under the per-core runtime-arg limit.
MAX_RUNS_PER_CORE = 160


def make_sharded_plan(
    shard_geometry, num_pages, aligned_page_size, memory_config, device, *, burst_pages=None, allowed_cores=None
):
    """shard_geometry = (Hp, Wp, sr, sc): the tensor's page grid and the shard's extent in pages.

    allowed_cores (row-major (x, y) tuples, Refinement 8): the cores of the one sub-device the program must sit on
    while a sub-device manager is loaded; None = the whole grid."""
    Hp, Wp, sr, sc = shard_geometry
    assert Hp * Wp == num_pages, (shard_geometry, num_pages)
    spec = memory_config.shard_spec
    firsts = tuple(i * sr * Wp + j * sc for i in range(-(-Hp // sr)) for j in range(-(-Wp // sc)))
    grid = device.compute_with_storage_grid_size()
    if memory_config.buffer_type == ttnn.BufferType.L1:
        # Shard order -> core order (ROW_MAJOR orientation: row-wise; COL_MAJOR: column-wise).
        row_wise = spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
        writers = [(c.x, c.y) for c in ttnn.corerange_to_cores(spec.grid, row_wise=row_wise)]
        if allowed_cores is not None and not set(writers) <= set(allowed_cores):
            # Some shard cores lie outside the allowed sub-device: its own cores write those shards remotely
            # (the sharded TensorAccessor addresses any core's shard over the NoC).
            writers = list(allowed_cores)
    elif allowed_cores is not None:
        writers = list(allowed_cores)
    else:
        # DRAM shards: the spec grid names DRAM banks, so worker cores in row-major order write them.
        writers = [(k % grid.x, k // grid.x) for k in range(grid.x * grid.y)]
    writers = tuple(writers[: max(1, min(len(firsts), len(writers)))])
    if burst_pages is None:
        burst_pages = max(1, MAX_WRITE_BURST_BYTES // aligned_page_size)
    plan = G6ZerosShardedPlan(num_pages, aligned_page_size, firsts, sr * sc, writers, burst_pages)
    assert plan.runs_per_core <= MAX_RUNS_PER_CORE, (plan.runs_per_core, MAX_RUNS_PER_CORE)
    return plan


def num_dram_banks(device) -> int:
    return num_banks(device, ttnn.BufferType.DRAM)


def num_banks(device, buffer_type=ttnn.BufferType.DRAM) -> int:
    """Interleaved banks of the output's buffer type (DRAM: one per DRAM bank; L1: one per worker core)."""
    return ttnn.get_memory_view(device, buffer_type).num_banks


PLACEMENTS = ("row_major", "bank_near")
DEFAULT_PLACEMENT = "bank_near"
DEFAULT_CORES_PER_BANK = 1
# banks_per_core default, keyed by "is DRAM": DRAM keeps one writer per bank (8, bank-near); L1 (one bank per
# worker core) groups this many banks per writer so a small L1 fill does not dispatch to the whole grid.
DEFAULT_BANKS_PER_CORE = {True: 1, False: 14}  # L1: 110 banks -> 8 writers (wall-clock sweep, Refinement 5)


def _place_cores(
    device, gx: int, gy: int, B: int, cores_per_bank: int, placement: str, n=None, allowed_cores=None
) -> tuple:
    """cores[k] for ordinal k = slot * B + bank. One source of truth for the bank -> core map.
    allowed_cores (row-major (x, y)): the only cores to place on (one sub-device); None = the whole grid."""
    n = B * cores_per_bank if n is None else n
    if placement == "row_major":
        if allowed_cores is not None:
            return tuple(allowed_cores[:n])
        return tuple((k % gx, k // gx) for k in range(n))
    assert placement == "bank_near", f"g6_zeros: unknown placement {placement!r}"
    # The writer runs on BRISC / NoC1 (WriterConfigDescriptor), so anchor on the NoC1-optimal workers.
    anchors = [(c.x, c.y) for c in ttnn.get_optimal_dram_bank_to_logical_worker_assignment(device, ttnn.NOC.NOC_1)]
    assert len(anchors) >= B, (len(anchors), B)
    free = set(allowed_cores) if allowed_cores is not None else {(x, y) for x in range(gx) for y in range(gy)}
    cores = []
    for s in range(cores_per_bank):
        for b in range(B):
            ax, ay = anchors[b]
            # Nearest free core; prefer the anchor's own row (short, link-disjoint write path to the bank).
            c = min(free, key=lambda p: (abs(p[1] - ay) * 2 + abs(p[0] - ax), p[1] != ay, p))
            free.remove(c)
            cores.append(c)
    return tuple(cores)


def make_plan(
    num_pages: int,
    aligned_page_size: int,
    device,
    *,
    cores_per_bank=None,
    burst_pages=None,
    placement=None,
    buffer_type=ttnn.BufferType.DRAM,
    banks_per_core=None,
    allowed_cores=None,
) -> G6ZerosPlan:
    """allowed_cores (row-major (x, y) tuples, Refinement 8): the cores of the one sub-device the program must sit
    on while a sub-device manager is loaded; None = the whole grid (the unrestricted plan, unchanged)."""
    grid = device.compute_with_storage_grid_size()
    gx, gy = grid.x, grid.y
    B = num_banks(device, buffer_type)
    G = gx * gy
    assert B <= G, f"g6_zeros: {B} {buffer_type} banks exceed the {G}-core grid"
    if cores_per_bank is None:
        cores_per_bank = DEFAULT_CORES_PER_BANK
    cores_per_bank = max(1, min(cores_per_bank, G // B, -(-num_pages // B)))
    if burst_pages is None:
        burst_pages = max(1, MAX_WRITE_BURST_BYTES // aligned_page_size)
    if placement is None:
        # bank_near anchors on the DRAM-bank workers; an L1-interleaved output has one bank per worker
        # core, so its writers take the grid in row-major order.
        placement = DEFAULT_PLACEMENT if buffer_type == ttnn.BufferType.DRAM else "row_major"
    if banks_per_core is None:
        banks_per_core = DEFAULT_BANKS_PER_CORE[buffer_type == ttnn.BufferType.DRAM]
    banks_per_core = max(1, min(banks_per_core, B))
    if allowed_cores is not None:
        A = len(allowed_cores)
        assert A >= 1, "g6_zeros: the sub-device has no Tensix cores"
        cores_per_bank = max(1, min(cores_per_bank, A // B))
        if banks_per_core == 1 and B * cores_per_bank > A:
            # Fewer cores than banks: each core writes several banks' runs (the inverse split).
            banks_per_core = -(-B // A)
        elif banks_per_core > 1 and -(-B // banks_per_core) > A:
            banks_per_core = -(-B // A)
        if banks_per_core > 1:
            placement = "row_major"
    if banks_per_core > 1:
        cores_per_bank = 1
        assert placement == "row_major", "g6_zeros: banks_per_core > 1 places its writers row-major"
    n = -(-B // banks_per_core) if banks_per_core > 1 else B * cores_per_bank
    cores = _place_cores(device, gx, gy, B, cores_per_bank, placement, n, allowed_cores)
    plan = G6ZerosPlan(
        num_pages, aligned_page_size, B, gx, gy, cores_per_bank, burst_pages, placement, cores, banks_per_core
    )
    covered = sum(r for _, runs in plan.core_runs() for _, r in runs)
    assert covered == num_pages, f"g6_zeros plan covers {covered} of {num_pages} pages"
    return plan


def _stable_hash(key) -> int:
    digest = hashlib.blake2b(repr(("g6_zeros", key)).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def create_program_descriptor(output_tensor: ttnn.Tensor, plan: G6ZerosPlan) -> ttnn.ProgramDescriptor:
    core_grid = plan.core_range_set()

    cb_zero_source = ttnn.CBDescriptor(
        total_size=plan.zero_source_bytes,
        core_ranges=core_grid,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=CB_ZERO_SOURCE,
                data_format=output_tensor.dtype,
                page_size=plan.zero_source_bytes,
            )
        ],
    )

    ct_args = [
        plan.num_banks,
        plan.burst_bytes,
        plan.aligned_page_size,
        CB_ZERO_SOURCE,
        plan.runs_per_core,
        int(plan.is_sharded),
    ]
    ct_args.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    rt_args = ttnn.RuntimeArgs()
    for k, runs in plan.core_runs():
        c = plan.core_coord(k)
        rt_args[c.x][c.y] = [v for run in runs for v in run]

    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_zeros_writer.cpp"),
        core_ranges=core_grid,
        compile_time_args=ct_args,
        runtime_args=rt_args,
        common_runtime_args=[output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )

    desc = ttnn.ProgramDescriptor(kernels=[writer], semaphores=[], cbs=[cb_zero_source])
    mc = output_tensor.memory_config()
    desc.custom_program_hash = _stable_hash(
        (str(output_tensor.dtype), str(output_tensor.layout), str(mc.buffer_type), str(mc.memory_layout)) + plan.key()
    )
    return desc

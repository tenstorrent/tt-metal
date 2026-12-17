# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sparse KVPE dispatch for GLM shared layers.

Shared layers reuse the previous full layer's top-k, so instead of gathering the whole prefix onto every chip,
sparse_kv_dispatch sends only the rows a requester's indices reference into that requester's compact buffer.
sparse_sdpa then reads the buffer through indices rewritten to compact slots. The plan is built on device, so it is
trace-safe.
"""

import itertools
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

import ttnn
from ttnn.core import divup

# Which of a requester's needed rows a dispatch sends: ALL, PREFIX (rows earlier chunks wrote) or REST.
SparseKvDispatchPart = ttnn.experimental.SparseKvDispatchPart


# sparse_kv_dispatch: the top rows of the chip, by the Ethernet cores (dispatch_grids())
KV_DISPATCH_TOP_ROWS = 3
# Blackhole: matmul LLKs on at most 110 cores at once (di/dt); data-movement cores do not count
SDPA_MAX_CORES = 110


def dispatch_grids(grid, query_rows: int):
    """(attention, dispatch) core grids of a compute grid `grid` when sparse_kv_dispatch runs beside sparse_sdpa.

    The dispatch takes the top rows, by the Ethernet cores. Attention takes cores of the rows below, row-major (any
    shape; its matmuls may run on at most 110 cores at once): for fewer query rows than cores, 2 cores a row
    (sparse_sdpa's small-S split-K: e.g. 32 rows on 64 cores); else the fewest that keep its busiest core at its
    whole-token count (GLM 12x10, 160 rows: 2 a core on 80 cores of rows 3-9, 4 left idle, rather than split-K on 84).
    Cores in neither grid stay idle."""
    if grid.y < 2:
        raise ValueError(f"sparse_kv_dispatch beside attention needs at least 2 grid rows, not {grid.y}")
    top = min(KV_DISPATCH_TOP_ROWS, grid.y - 1)
    avail = min(grid.x * (grid.y - top), SDPA_MAX_CORES)
    if query_rows <= avail:
        cores = min(2 * query_rows, avail)
    else:
        cores = divup(query_rows, divup(query_rows, avail))
    full, rem = divmod(cores, grid.x)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, top), ttnn.CoreCoord(grid.x - 1, top + full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, top + full), ttnn.CoreCoord(rem - 1, top + full)))
    dispatch = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, top - 1))])
    return ttnn.CoreRangeSet(ranges), dispatch


_PLAN_GENERATIONS = itertools.count(1)  # (32-bit on device: wraps after 4G plan builds)


@dataclass
class SparseKvDispatchPlan:
    table: ttnn.Tensor  # this chip's owner-major plan table; the dispatch exchanges the tables through `inbox`
    compact_indices: ttnn.Tensor
    stripe_chunk: int
    max_rows: int
    inbox: ttnn.Tensor
    # The plan's rank table: the dispatch lands rows at their compact pages.
    rank_table: ttnn.Tensor
    replay_buffer: ttnn.Tensor
    # The first dispatch records routes and exchanges slices for this axis. Later calls reuse both.
    sp_axis: int | None = None
    # this plan build's number: the record holds it, a replay of another build routes instead (exact)
    generation: int = field(default_factory=lambda: next(_PLAN_GENERATIONS))


@dataclass(frozen=True)
class PresendStep:
    """The attention step a pre-send fills the buffer for, in a packed forward (several chunks per forward): the
    step that runs next. Within a layer that is the next chunk (layer_offset 0); after a layer's last chunk it is the
    next layer's first chunk (layer_offset 1). Its prefix (rows below its chunk start) is complete by then: a slot's
    earlier chunks in the same forward run their attention steps, and so write that layer's KV, before it.

    indices: that step's top-k, or None for the pre-sending step's own (the next layer reusing this chunk's).
    cache_user_id, kv_actual_isl: its chunk's slot and start (eager); metadata: its chunk's metadata (traced)."""

    layer_offset: int
    indices: ttnn.Tensor | None = None
    cache_user_id: int = 0
    kv_actual_isl: int = 0
    metadata: list | None = None


@dataclass(frozen=True)
class DispatchStep:
    """A dispatched attention step's sends, planned before its KV is written: `part` of `plan`'s rows into the
    compact buffer of `parity`, and `presend`, the next step's pre-send to run beside its attention (or None)."""

    plan: SparseKvDispatchPlan
    parity: int | None
    part: SparseKvDispatchPart
    presend: Callable[[], ttnn.Tensor] | None


# One chunk per forward: the step after this one is the next layer's, on the same chunk.
SAME_CHUNK_NEXT_LAYER = "same_chunk_next_layer"


def packed_presend_targets(nonempty: list[bool]) -> dict[int, tuple[int, int]]:
    """For each chunk position that runs its attention step, the step after it: (layer_offset, chunk position).

    Empty positions (False) run no attention step in an eager forward and are skipped; a traced forward runs every
    position, so passes all True. The last running position points at the next layer's first running position."""
    running = [k for k, real in enumerate(nonempty) if real]
    targets = {k: (0, nxt) for k, nxt in zip(running, running[1:])}
    if running:
        targets[running[-1]] = (1, running[0])
    return targets


def sparse_kv_dispatch_supported(mesh_device, stripe_chunk: int, max_rows: int, links: int) -> bool:
    """Whether the dispatch can serve a cache of `max_rows` rows in blocks of `stripe_chunk` rows on this mesh with
    `links` fabric links (the op's own check); otherwise shared layers gather the whole prefix."""
    return ttnn.experimental.is_sparse_kv_dispatch_supported(mesh_device, stripe_chunk, max_rows, links)


def _replicated(mesh_device, host, dtype, layout):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


class SparseKvDispatchPlanner:
    """Plans, buffers, semaphores and sub-device managers of the dispatch, shared by every MLA layer of a mesh.

    Trace-safe: on the metadata path (PREFILL_USE_TRACE=1) nothing depends on a host value that changes per chunk or
    request. The plan reads the chunk start from metadata[1] on device, so the cache key holds that tensor's address,
    not its value (a layer that computes its own indices calls invalidate()); the dispatch reads the cache slot from
    metadata[0]. Buffers, semaphores and sub-device managers are created on first use, which the warm pass does before
    any trace capture."""

    def __init__(self, mesh_device, links: int):
        self.mesh_device = mesh_device
        self.links = links
        # Plan key -> plan, for every distinct (indices, chunk start) since the last invalidate(): one per chunk of a
        # packed forward, so each shared layer reuses all of them instead of rebuilding them chunk after chunk.
        self._plans: dict = {}
        # Plans built, counted on the host.
        self.builds = 0
        # One inbox and one routing record per cached plan slot (a later call on a plan reuses its exchanged slices and
        # its record), kept across invalidate() so the warm pass allocates them and traced replays reuse them.
        self._inbox = {}
        self._replay = {}
        self._buffers = {}
        self._managers = {}  # Cached by the complete sub-device partition.
        self._join_tile = None  # see join_dispatch
        # layer index -> (plan, buffer parity): the plan whose prefix rows the previous attention step already sent,
        # beside its attention, into that buffer (None: the dense gather buffer)
        self.prefetched = {}
        # Pre-sends on/off, for comparing against sending every row in line (tests).
        self.presend = True
        # Set only while warming or capturing a trace in which all full layers dispatch. The cutoff used to
        # select that trace belongs to the runtime, since several runtimes can share this mesh.
        self.full_layers_dispatch = False
        # Sends enqueued by part name (ALL / PREFIX / REST), counted on the host as they are enqueued.
        self.dispatches = Counter()
        # sparse_kv_dispatch: its four persistent words a program variant, made on first use
        self._dispatch_semaphores = {}

    def dispatch_semaphores(self, grid_key):
        """sparse_kv_dispatch's four persistent words for program variant `grid_key` (grid and placement): made on
        first use (the warm pass, before any trace capture) and shared by every layer."""
        # One set per program variant: the fence pairs each TX with its neighbour's TX of the same program, whose cores
        # differ between variants. Shared words let one chip's next call (the other variant) release a neighbour's TX
        # still in the previous call, which then sends into landing pools not yet set up (non-deterministic rows).
        if grid_key not in self._dispatch_semaphores:
            grid = self.mesh_device.compute_with_storage_grid_size()
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
            l1_small = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1_SMALL).total_bytes_per_bank > 0
            buffer_type = ttnn.BufferType.L1_SMALL if l1_small else ttnn.BufferType.L1
            self._dispatch_semaphores[grid_key] = [
                ttnn.create_global_semaphore(self.mesh_device, cores, 0, buffer_type) for _ in range(4)
            ]
        return self._dispatch_semaphores[grid_key]

    def dispatch(
        self,
        storage: ttnn.Tensor,
        output: ttnn.Tensor,
        plan: SparseKvDispatchPlan,
        part: SparseKvDispatchPart,
        *,
        query_rows: int,
        sp_axis: int,
        single_program: bool = False,
        **slot,
    ) -> ttnn.Tensor:
        """Moves the rows of `plan`'s `part` from `storage` into `output` (the compact buffer) with sparse_kv_dispatch
        on the dispatch grid of grids(query_rows). Plan once, dispatch many: the first call on a plan build exchanges
        its slices and records the routing of its own rows, later ones skip the exchange and replay the record.
        single_program: one program for the mesh rather than one a chip (for the rest after a pre-send: its ports need
        little bandwidth, and per-chip programs cost more host time a call). `slot`: the cache slot
        kwargs (batch_index, or batch_index_tensor with batch_slot_num_layers / batch_slot_layer_idx)."""
        reuse_plan = plan.sp_axis is not None
        if reuse_plan and plan.sp_axis != sp_axis:
            raise ValueError(f"a plan exchanged for sp_axis {plan.sp_axis} cannot be dispatched with sp_axis {sp_axis}")
        _, grid = self.grids(query_rows)
        # (one set of persistent words a program variant: the single program puts its TX cores elsewhere than the
        # per-chip placement, so their fence words must differ)
        sems = self.dispatch_semaphores(grid_key=(single_program, query_rows))
        out = ttnn.experimental.sparse_kv_dispatch(
            storage,
            output_tensor=output,
            table=plan.table,
            rank_table=plan.rank_table,
            inbox=plan.inbox,
            stripe_chunk=plan.stripe_chunk,
            max_rows=plan.max_rows,
            fence_semaphore=sems[0],
            arrived_semaphore=sems[1],
            barrier_semaphore=sems[2],
            inbox_semaphore=sems[3],
            num_links=self.links,
            core_grid=grid,
            part=part,
            skip_exchange=reuse_plan,
            sp_axis=sp_axis,
            single_program=single_program,
            replay=2 if reuse_plan else 1,
            replay_buffer=plan.replay_buffer,
            replay_generation=plan.generation & 0xFFFFFFFF,
            **slot,
        )
        # (marked only once the call is enqueued: a call that raised leaves the plan to exchange and record again)
        plan.sp_axis = sp_axis
        self.dispatches[part.name] += 1
        return out

    def _replay_buffer(self, slot: int, max_rows: int, stripe_chunk: int):
        """Plan slot `slot`'s sparse_kv_dispatch routing record (made on first use, before any capture)."""
        key = (slot, max_rows, stripe_chunk)
        if key not in self._replay:
            spec = ttnn.experimental.sparse_kv_dispatch_replay_spec(self.mesh_device, max_rows, stripe_chunk)
            self._replay[key] = ttnn.allocate_tensor_on_device(spec, self.mesh_device)
        return self._replay[key]

    def grids(self, query_rows: int):
        """(attention, dispatch) core grids for sparse_sdpa beside the next layer's prefix dispatch (dispatch_grids)."""
        return dispatch_grids(self.mesh_device.compute_with_storage_grid_size(), query_rows)

    def prefetch_manager(self, query_rows: int, *, history_core=None, history_in_attention: bool = False):
        """Sub-device manager that runs attention (sub-device 0, whose cores sparse_sdpa takes by default) beside the
        next layer's prefix dispatch (sub-device 1), on grids(query_rows). Created at init, outside any trace capture.
        """
        if history_in_attention and history_core is None:
            raise ValueError("The combined attention program requires a history core")
        key = (query_rows, None if history_core is None else (history_core.x, history_core.y), history_in_attention)
        if key not in self._managers:
            attention, dispatch = self.grids(query_rows)
            devices = [ttnn.SubDevice([attention]), ttnn.SubDevice([dispatch])]
            if history_core is not None:
                if attention.contains(history_core) or dispatch.contains(history_core):
                    raise ValueError("History worker must be outside attention and dispatch")
                worker = ttnn.CoreRange(history_core, history_core)
                if history_in_attention:
                    # Give the program one extra worker without changing SDPA's compute grid.
                    devices[0] = ttnn.SubDevice([ttnn.CoreRangeSet([*attention.ranges(), worker])])
                else:
                    devices.append(ttnn.SubDevice([ttnn.CoreRangeSet([worker])]))
            self._managers[key] = self.mesh_device.create_sub_device_manager(devices, 0)
        if self._join_tile is None:
            self._join_tile = ttnn.from_torch(
                torch.zeros(1, 1, ttnn.TILE_SIZE, ttnn.TILE_SIZE),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        return self._managers[key]

    def history_prefetch_manager(self):
        """On the 12x10 grid a history-only transfer needs just the top row.
        Keep its 108-core attention split with the other mesh-owned managers.
        """
        key = "history"
        if key not in self._managers:

            def rows(first, last):
                rect = ttnn.CoreRange(ttnn.CoreCoord(0, first), ttnn.CoreCoord(11, last))
                return ttnn.SubDevice([ttnn.CoreRangeSet([rect])])

            self._managers[key] = self.mesh_device.create_sub_device_manager([rows(1, 9), rows(0, 0)], 0)
        return self._managers[key]

    def join_dispatch(self, query_rows: int):
        """With prefetch_manager(query_rows) loaded: a one-tile op on one dispatch core. Launches go out in order, each
        once its sub-device's earlier programs are done, so a program enqueued after this one launches only once the
        dispatch sub-device's earlier work is done."""
        core = self.grids(query_rows)[1].ranges()[0].start
        ttnn.relu(
            self._join_tile,
            output_tensor=self._join_tile,
            sub_core_grids=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        )

    def release(self):
        """Unregister the sub-device managers before the mesh closes."""
        if self._join_tile is not None:
            ttnn.deallocate(self._join_tile)
            self._join_tile = None
        if self._managers:
            self.mesh_device.clear_loaded_sub_device_manager()
            for manager in self._managers.values():
                self.mesh_device.remove_sub_device_manager(manager)
            self._managers.clear()

    def compact_buffer(
        self, parity: int, like: ttnn.Tensor, *, distinct_rows: int, max_rows: int, stripe_chunk: int
    ) -> ttnn.Tensor:
        """The compact buffer for `parity`, for up to `distinct_rows` dispatched rows of `like`'s rows; created by the
        op once and reused by every chunk. A chip's distinct rows are at most its query rows x top-k, so the buffer is
        sized from the chunk, not from the cache."""
        key = (parity, like.shape[-1], like.dtype, distinct_rows, max_rows, stripe_chunk)
        if key not in self._buffers:
            self._buffers[key] = ttnn.experimental.sparse_kv_dispatch_create_output_buffer(
                self.mesh_device,
                distinct_rows=distinct_rows,
                max_rows=max_rows,
                stripe_chunk=stripe_chunk,
                row_width=like.shape[-1],
                dtype=like.dtype,
            )
        return self._buffers[key]

    def invalidate(self):
        """Drop the cached plans: new indices arrived in the same buffers (the indexer rewrote them, or the previous
        pipeline stage sent them). The inboxes and records are kept."""
        self._plans.clear()
        self.prefetched.clear()

    def plan(
        self,
        indices: ttnn.Tensor,
        *,
        stripe_chunk: int,
        max_rows: int,
        chunk_start: int = 0,
        chunk_start_tensor: ttnn.Tensor | None = None,
    ) -> SparseKvDispatchPlan:
        """The plan for `indices`, cached across the layers that reuse them, one per chunk of a packed forward. On a
        traced replay the plan op reads the chunk start from chunk_start_tensor on device, so one cached plan serves
        any chunk at that metadata slot; eagerly it takes chunk_start as a runtime arg."""
        # Keyed by buffer address: full layers rewrite the shared indices buffer in place and call invalidate(), as
        # does a pipeline stage's first layer, so an unchanged address means the same indices.
        if chunk_start_tensor is None:
            start_key = ("scalar", chunk_start)
        else:
            start_key = ("tensor", chunk_start_tensor.buffer_address())
        key = (indices.buffer_address(), stripe_chunk, max_rows, start_key)
        plan = self._plans.get(key)
        if plan is None:
            plan = self._build(
                len(self._plans),
                indices,
                stripe_chunk,
                max_rows,
                chunk_start,
                chunk_start_tensor,
            )
            self._plans[key] = plan
        return plan

    def _build(self, slot, indices, stripe_chunk, max_rows, chunk_start, chunk_start_tensor):
        n = self.mesh_device.get_num_devices()
        table, compact_indices, rank_table = ttnn.experimental.sparse_kv_plan(
            indices,
            stripe_chunk=stripe_chunk,
            max_rows=max_rows,
            chunk_start=None if chunk_start_tensor is not None else chunk_start,
            chunk_start_tensor=chunk_start_tensor,
        )
        self.builds += 1
        slot_words = ttnn.experimental.sparse_kv_dispatch_inbox_slot_bytes(max_rows, stripe_chunk, n) // 4
        # A traced stage can alternate physical and virtual ranges in the same
        # plan slot. Keep both inbox sizes alive from warm-up through replay.
        inbox_key = (slot, slot_words)
        if inbox_key not in self._inbox:
            self._inbox[inbox_key] = _replicated(
                self.mesh_device,
                torch.zeros(1, 1, n, slot_words, dtype=torch.int32),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
            )
        return SparseKvDispatchPlan(
            table=table,
            compact_indices=compact_indices,
            stripe_chunk=stripe_chunk,
            max_rows=max_rows,
            inbox=self._inbox[inbox_key],
            rank_table=rank_table,
            replay_buffer=self._replay_buffer(slot, max_rows, stripe_chunk),
        )

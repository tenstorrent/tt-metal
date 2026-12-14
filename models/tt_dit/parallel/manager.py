# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from enum import Enum

import torch
from loguru import logger

import ttnn

from ..utils.tensor import local_device_to_torch

# get_ag_hyperparams gives inputs with at least this many rows (shape[2]) more
# workers per link. A gather whose rows follow the input size passes it as
# all_gather's hyperparam_rows to use those at every size.
AG_LARGE_ROWS = 513


def _deallocate_entry(entry):
    # A flat [ping, pong] pair, or [[intermediate, output], ...] pairs where either half may be None.
    if entry is None:
        return
    if isinstance(entry, (list, tuple)):
        for item in entry:
            _deallocate_entry(item)
    else:
        ttnn.deallocate(entry)


_2D_FABRICS = {
    ttnn.FabricConfig.FABRIC_2D,
    ttnn.FabricConfig.FABRIC_2D_TORUS_X,
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y,
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY,
    ttnn.FabricConfig.MGD_DEFAULT,
}
_REQUESTS = (ttnn.Topology.Linear, ttnn.Topology.Ring, ttnn.Topology.Mesh, ttnn.Topology.Torus)


class CCLOp(Enum):
    REDUCE_SCATTER = "reduce_scatter"


def _deallocate_entry(entry):
    # A flat [ping, pong] pair, or [[intermediate, output], ...] pairs; a None entry or half is skipped.
    if entry is None:
        return
    if isinstance(entry, (list, tuple)):
        for item in entry:
            _deallocate_entry(item)
    else:
        ttnn.deallocate(entry)


class CCLManager:
    """
    Manages parallelization of DiT model.

        - stores mesh device, num links, and the topology of each mesh axis (`get_topology`)
        - caches ping pong buffers and semaphores
        - sets up one SubDevice spanning all compute cores
    """

    def __init__(
        self,
        mesh_device,
        num_links=1,
        topology=None,
    ):
        self.mesh_device = mesh_device
        self.num_links = num_links
        self._topologies = self._usable(topology)
        self._linear_request = topology in (ttnn.Topology.Linear, ttnn.Topology.Mesh)
        self._pair_link_counts = {}
        # Ops that take one topology read this: Torus runs Ring, Mesh Linear, and None Ring if an axis rings.
        if topology is None:
            topology = ttnn.Topology.Ring if ttnn.Topology.Ring in self._topologies else ttnn.Topology.Linear
        self.topology = {ttnn.Topology.Torus: ttnn.Topology.Ring, ttnn.Topology.Mesh: ttnn.Topology.Linear}.get(
            topology, topology
        )
        self._op_topologies = {}

        # Cache for ping pong buffers: key = (shape_tuple, dim, mesh_axis, rs topology), value = [buffer1, buffer2]
        self._ping_pong_buffer_cache = {}
        self._ping_pong_buffer_indices = {}
        self._used_ping_pong_keys = set()

        # Ping-pong pool of persistent stats buffers for the fused distributed-norm op,
        # keyed by the caller's shape/config key. See get_fused_norm_stats_buffer.
        self._fused_norm_stats_buffer_cache = {}

        # Lazily-allocated ping-pong pool of semaphore lists for the strided all-gather-matmul op
        self._strided_ag_mm_sem_cache = {}
        self._strided_ag_mm_sem_idx = {}
        # Single shared MM->RS progress counter array. See get_mm_progress_counters_buffer.
        self._mm_progress_counters_buffer = None
        # Single shared RS->MM window credit array. See get_mm_credit_counters_buffer.
        self._mm_credit_counters_buffer = None

        # Setup semaphores
        self._init_subdevice()

        # Initialize semaphores for reduce scatter and all gather and neighbor pad
        self._init_semaphores()
        # Barrier: GlobalSemaphores are created + zeroed with per-device work; without a
        # sync here a fast device can start an op and fire a cross-device atomic-inc at a
        # peer whose semaphore isn't created/zeroed yet -> the inc is lost (ops that read
        # the semaphore without re-zeroing at startup then desync / hang). Mirrors the
        # post-buffer-creation syncs in the ping-pong buffer getters.
        ttnn.synchronize_device(self.mesh_device)
        self.rs_ping_pong_idx = [0, 0]
        self.rs_ping_pong_idx_fused = [0, 0]
        self.ag_ping_pong_idx = [0, 0]
        self.exp_ring_ping_pong_idx = [0, 0]
        self.np_ping_pong_idx = [0, 0]
        self.np_fused_ping_pong_idx = [0, 0]
        self.sr_ping_pong_idx = [0, 0]
        self.barrier_idx = [0, 0]
        self.barrier_fused_idx = [0, 0]

    def _init_subdevice(self):
        compute_grid_size = self.mesh_device.compute_with_storage_grid_size()
        self.ccl_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
        )

        self.ccl_sub_device_id = ttnn.SubDeviceId(0)

    def _init_semaphores(self):
        # Initialize semaphores for reduce scatter ping pong - separate for each mesh axis
        rs_n_sems = 3 * 2  # 3 semaphores * 2 for ping pong
        self.rs_ping_pong_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(rs_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(rs_n_sems)],
        }

        # 3 * 2 for ping pong semaphores for fused reduce scatter
        self.rs_ping_pong_semaphores_fused = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(rs_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(rs_n_sems)],
        }

        # Initialize semaphores for all gather ping pong - separate for each mesh axis
        ag_n_sems = 2 * 2  # 2 semaphores * 2 for ping pong (2 buffers)
        self.ag_ping_pong_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(ag_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(ag_n_sems)],
        }

        # Initialize exp ring joint SDPA semaphores (num_links per set, 2 sets for ping pong)
        exp_ring_n_sems = self.num_links * 2
        self.exp_ring_ping_pong_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(exp_ring_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(exp_ring_n_sems)],
        }

        # Initialize neighbor pad semaphores (standalone NP path)
        np_n_sems = 1 * 2
        self.np_ping_pong_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(np_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(np_n_sems)],
        }

        # Initialize slice reshard semaphores
        sr_n_sems = 1 * 2
        self.sr_ping_pong_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(sr_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(sr_n_sems)],
        }

        # Initialize barrier semaphore
        barrier_n_sems = 1 * 2
        self.barrier_semaphores = {
            0: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(barrier_n_sems)],
            1: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(barrier_n_sems)],
        }

        # Separate semaphores for fused NP+Conv3d path to avoid state conflicts when standalone NP and fused ops.
        # Per-(region,link) progress sems cover 4 face regions {H-top, H-bot, W-left, W-right} per link.
        # These three pools allocate on first use: nothing selects the fused path yet, and a global
        # semaphore is a device resource held for the lifetime of every CCLManager.
        self._np_fused_n_sems = np_n_sems
        self._barrier_fused_n_sems = barrier_n_sems
        self._np_region_n_sems = 4 * self.num_links
        self.np_fused_ping_pong_semaphores = None
        self.barrier_fused_semaphores = None
        self.np_region_progress_semaphores = None

    def get_dim(self, dim, shape):
        if dim < 0:
            dim += len(shape)
        return dim

    def get_rs_ping_pong_buffer(
        self,
        shape,
        dim,
        mesh_axis,
        return_output_buffer: bool = True,
        return_intermediate: bool = True,
        device_synchronize: bool = True,
        rows: int | None = None,
    ):
        """
        Get or create ping pong buffers for reduce scatter operations.
        Caches buffers based on shape, dim, and mesh_axis.

        Args:
            shape: Tensor shape tuple
            dim: Dimension for the operation
            mesh_axis: Mesh axis for parallelization
            rows: Rows to allocate the intermediate with along the row dim (-2)
                instead of `shape`'s, so varying row counts up to it share one
                pair. Only the line topology's tiled intermediate takes a larger
                buffer, and the output must match the input's rows, so it needs
                `return_output_buffer=False`.

        Returns:
            Current ping pong buffer (alternates between two buffers)
        """
        # Create cache key from the parameters
        shape = tuple(shape)
        dim = self.get_dim(dim, shape)
        if rows is not None:
            row_dim = len(shape) - 2
            assert (
                self._minimal_rs_topology(mesh_axis) == ttnn.Topology.Linear
            ), "rows= needs the line topology's tiled intermediate"
            assert not return_output_buffer, "rows= sizes the intermediate only; the output must match the input"
            assert dim != row_dim, f"rows={rows} sizes the row dim, which is the scatter dim {dim} of {shape}"
            assert shape[row_dim] <= rows, f"{shape} has more rows than the pair's capacity {rows}"
            shape = (*shape[:row_dim], rows, *shape[row_dim + 1 :])
        topology = self._minimal_rs_topology(mesh_axis)
        cache_key = (shape, dim, mesh_axis, topology) if rows is None else ("rs_rows", shape, dim, mesh_axis, topology)

        # Create buffers if not cached
        if cache_key not in self._ping_pong_buffer_cache:
            # Synchronize devices to ensure all are ready to allocate and proceed
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)
            # Create two buffers for ping pong
            buffers = []
            output_buffer_shape = list(shape)
            output_buffer_shape[dim] //= self.mesh_device.shape[mesh_axis]

            # The op's tiled intermediate is input-shaped, except on Linear topology where it holds
            # two slices stacked on dim 0. Matching this exactly is required: reduce_scatter rejects
            # an intermediate that is neither the tiled spec nor the contiguous staging buffer.
            # TODO: Switch over to using reduce_scatter_minimal_async_create_intermediate_buffer.
            intermediate_buffer_shape = list(shape)
            if topology == ttnn.Topology.Linear:
                intermediate_buffer_shape[0] *= 2
            for _ in range(2):
                # Device-native, uninitialized allocation: these scratch ping-pong
                # buffers are fully overwritten by the reduce-scatter op, so no
                # zero-init is needed.
                intermediate_buffer = (
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape(intermediate_buffer_shape),
                        ttnn.bfloat16,
                        ttnn.TILE_LAYOUT,
                        self.mesh_device,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                    if return_intermediate
                    else None
                )
                output_buffer = (
                    ttnn.allocate_tensor_on_device(
                        ttnn.Shape(output_buffer_shape),
                        ttnn.bfloat16,
                        ttnn.TILE_LAYOUT,
                        self.mesh_device,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                    if return_output_buffer
                    else None
                )
                buffers.append([intermediate_buffer, output_buffer])

            self._ping_pong_buffer_cache[cache_key] = buffers
            self._ping_pong_buffer_indices[cache_key] = 0
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)

        # Get current buffer and alternate index
        current_idx = self._ping_pong_buffer_indices[cache_key]
        self._ping_pong_buffer_indices[cache_key] = 1 - current_idx

        return self._ping_pong_entry(cache_key)[current_idx]

    def get_ag_ping_pong_buffer(
        self, shape, dim, mesh_axis, dtype=ttnn.bfloat16, device_synchronize=True, capacity=None, rows=None
    ):
        """
        Get or create ping pong buffers for all gather operations.
        Caches buffers based on shape, dim, and mesh_axis.

        Args:
            shape: Tensor shape tuple
            dim: Dimension for the operation
            mesh_axis: Mesh axis for parallelization
            capacity: Rows to allocate along `dim` instead of the gathered size, so varying
                gathered lengths up to it share one pair.
            rows: Rows to allocate along the row dim (-2) instead of `shape`'s, so varying row
                counts up to it share one pair; the consumer must read only `shape`'s rows.

        Returns:
            Current ping pong buffer (alternates between two buffers)
        """
        # Create cache key from the parameters (use different namespace than rs)
        shape = tuple(shape)
        dim = self.get_dim(dim, shape)
        output_buffer_shape = list(shape)
        output_buffer_shape[dim] = capacity or shape[dim] * self.mesh_device.shape[mesh_axis]
        if rows is not None:
            row_dim = len(output_buffer_shape) - 2
            assert dim != row_dim, f"rows={rows} sizes the row dim, which is the gather dim {dim} of {tuple(shape)}"
            assert shape[row_dim] <= rows, f"{tuple(shape)} has more rows than the pair's capacity {rows}"
            output_buffer_shape[row_dim] = rows
        cache_key = ("ag", tuple(output_buffer_shape), dim, mesh_axis, dtype)

        # Create buffers if not cached
        if cache_key not in self._ping_pong_buffer_cache:
            # Synchronize devices to ensure all are ready to allocate and proceed
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)
            # Create two buffers for ping pong
            buffers = []
            for _ in range(2):
                # Device-native, uninitialized allocation: the all-gather fully
                # overwrites this buffer, so no zero-init is needed.
                try:
                    output_buffer = ttnn.allocate_tensor_on_device(
                        ttnn.Shape(output_buffer_shape),
                        dtype,
                        ttnn.TILE_LAYOUT,
                        self.mesh_device,
                        ttnn.DRAM_MEMORY_CONFIG,
                    )
                except RuntimeError:
                    # The caller's live tensors are still on device here, so this is the exact
                    # picture at the failure (no-op unless MINIMAX_H3_DRAM_PROBE=1).
                    from ..utils import dram_probe

                    dram_probe.report(f"OOM allocating ag ping-pong {cache_key} ({len(buffers)} of 2 done)")
                    raise
                buffers.append(output_buffer)

            self._ping_pong_buffer_cache[cache_key] = buffers
            self._ping_pong_buffer_indices[cache_key] = 0
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)

        # Get current buffer and alternate index
        current_idx = self._ping_pong_buffer_indices[cache_key]
        self._ping_pong_buffer_indices[cache_key] = 1 - current_idx

        return self._ping_pong_entry(cache_key)[current_idx]

    @contextmanager
    def transient_ping_pong_buffers(self):
        """Free every ping-pong buffer first allocated inside this scope when it exits.

        The cache is keyed by shape and never evicts, which is right for shapes a trace bakes --
        but a stage whose shapes vary per request (the text conditioner's presentation-length
        gathers) would grow the cache by a fresh pair per distinct length, permanently. Wrapping
        that stage frees exactly the pairs it added; pairs that existed before the scope --
        including every trace-referenced one -- are untouched. Only for UNTRACED stages: freeing
        a buffer a live capture references corrupts its replays.
        """

        before = set(self._ping_pong_buffer_cache)
        try:
            yield
        finally:
            self.free_ping_pong_buffers([k for k in self._ping_pong_buffer_cache if k not in before])

    def _ping_pong_entry(self, key):
        self._used_ping_pong_keys.add(key)
        return self._ping_pong_buffer_cache[key]

    def ping_pong_keys(self) -> set:
        return set(self._ping_pong_buffer_cache)

    def take_used_ping_pong_keys(self) -> set:
        """The keys of the ping-pong pairs the getters returned since the last call."""
        used, self._used_ping_pong_keys = self._used_ping_pong_keys, set()
        return used

    def free_ping_pong_buffers(self, keys):
        """Free the ping-pong pairs of `keys` (one already freed is skipped); the next getter call for one allocates it
        again. Untraced only."""
        for key in keys:
            _deallocate_entry(self._ping_pong_buffer_cache.pop(key, None))
            self._ping_pong_buffer_indices.pop(key, None)
            self._used_ping_pong_keys.discard(key)

    def get_rs_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for reduce scatter ping pong operations.

        Args:
            mesh_axis: The mesh axis (0 or 1) to get semaphores for

        Returns:
            List of 3 semaphores for the current ping pong cycle
        """
        cur_idx = self.rs_ping_pong_idx[mesh_axis]
        n_sems = 3
        self.rs_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.rs_ping_pong_semaphores[mesh_axis][cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_rs_ping_pong_semaphore_fused(self, mesh_axis):
        """
        Get semaphores for reduce scatter ping pong operations.

        Args:
            mesh_axis: The mesh axis (0 or 1) to get semaphores for

        Returns:
            List of 3 semaphores for the current ping pong cycle
        """
        cur_idx = self.rs_ping_pong_idx_fused[mesh_axis]
        n_sems = 3
        self.rs_ping_pong_idx_fused[mesh_axis] = (cur_idx + 1) % 2
        return self.rs_ping_pong_semaphores_fused[mesh_axis][cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_ag_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for all gather ping pong operations.

        Args:
            mesh_axis: The mesh axis (0 or 1) to get semaphores for

        Returns:
            List of 2 semaphores for the current ping pong cycle
        """
        cur_idx = self.ag_ping_pong_idx[mesh_axis]
        n_sems = 2
        self.ag_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.ag_ping_pong_semaphores[mesh_axis][cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_strided_ag_mm_semaphore(self, mesh_axis, num_workers_per_link):
        """
        Get semaphores for the strided all-gather-matmul op (strided_all_gather_minimal_matmul_async).

        Unlike the 2-semaphore all-gather path, the strided op needs 2 out-ready semaphores plus
        2 * num_links * num_workers_per_link per-worker aggregator semaphores (incremented over the
        fabric by writer workers on the receiving device), all in a single list. A 2-deep ping-pong
        pool is allocated lazily per (mesh_axis, num_workers_per_link) and rotated on each call.

        Args:
            mesh_axis: The mesh axis (0 or 1) to get semaphores for
            num_workers_per_link: The op's num_workers_per_link (sets the aggregator-sem count)

        Returns:
            List of (2 + 2 * num_links * num_workers_per_link) GlobalSemaphores for this cycle
        """
        cache_key = (mesh_axis, num_workers_per_link)
        if cache_key not in self._strided_ag_mm_sem_cache:
            ttnn.synchronize_device(self.mesh_device)
            n_sems = 2 + 2 * self.num_links * num_workers_per_link
            self._strided_ag_mm_sem_cache[cache_key] = [
                [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(n_sems)]
                for _ in range(2)
            ]
            self._strided_ag_mm_sem_idx[cache_key] = 0
            ttnn.synchronize_device(self.mesh_device)

        cur_idx = self._strided_ag_mm_sem_idx[cache_key]
        self._strided_ag_mm_sem_idx[cache_key] = 1 - cur_idx
        return self._strided_ag_mm_sem_cache[cache_key][cur_idx]

    def get_fused_norm_stats_buffer(self, key, create_buffer, device_synchronize=True):
        """Own the ping-pong pool + lifetime of the fused distributed-norm op's persistent
        stats (all-gather scratch) buffer.

        `create_buffer` is a 0-arg factory that returns a freshly allocated buffer (or None
        when the op needs no AG scratch — the non-MUX / no-all-gather path). A 2-deep pool is
        allocated once per `key` and rotated on each call, so the buffer handed out is free of
        the previous invocation's in-flight AG traffic (paired with the 2-set AG-semaphore
        ping-pong from get_ag_ping_pong_semaphore). The pool lives as long as this CCLManager.

        The caller is responsible for creating the buffer correctly for its parameters (shape,
        num_links, weight/RoPE, norm type) inside `create_buffer` and for encoding those in
        `key`; num_links MUST match the op's num_preferred_links or the gather geometry desyncs.

        Returns the buffer to pass as persistent_output_buffer, or None on the no-AG path.
        """
        entry = self._fused_norm_stats_buffer_cache.get(key)
        if entry is None:
            entry = {"bufs": [create_buffer() for _ in range(2)], "idx": 0}
            self._fused_norm_stats_buffer_cache[key] = entry
            # Barrier before first use: ensure every device has allocated the persistent
            # stats buffer (and its DRAM scratch is live) before any device launches the op
            # and writes/atomic-incs into a peer's copy over fabric.
            if entry["bufs"][0] is not None and device_synchronize:
                ttnn.synchronize_device(self.mesh_device)
        bufs = entry["bufs"]
        if bufs[0] is None:
            return None
        buf = bufs[entry["idx"]]
        entry["idx"] = (entry["idx"] + 1) % len(bufs)
        return buf

    def get_mm_progress_counters_buffer(self):
        """Own the progress-counter array for the fused matmul -> strided reduce-scatter op's
        per-core MM->RS signaling: one uint32 slot per matmul core, one row per core.

        Same per-core row as the array the op allocates for itself, over the whole compute grid
        rather than just the RS worker cores, and allocated once here instead of per compiled
        program. The op's own copy is retained for as long as the program stays cached, and because
        L1 is handed out top-down each of those small permanent blocks pins the freed space above it,
        which eventually leaves a later op (the VAE's ring joint SDPA) short of contiguous L1 for its
        circular buffers.
        """
        if self._mm_progress_counters_buffer is None:
            grid = self.mesh_device.compute_with_storage_grid_size()
            slots = grid.x * grid.y
            self._mm_progress_counters_buffer = ttnn.allocate_tensor_on_device(
                ttnn.Shape([slots, slots]),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                self.mesh_device,
                ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(self.ccl_cores, [1, slots], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
        return self._mm_progress_counters_buffer

    def get_mm_credit_counters_buffer(self):
        """Own the credit-counter array for the fused matmul -> strided reduce-scatter op's
        rolling L1 window (mm_window_blocks): one uint32 slot per RS reader, one row per matmul
        core. The RS readers bump their slot on every matmul core as they release an M block; the
        matmul waits on the minimum across readers before recycling a window slot.

        The counterpart of get_mm_progress_counters_buffer, and shared for the same reason: the
        op's per-program fallback allocation is retained for as long as the program stays cached,
        and each of those small permanent L1 blocks pins the freed space above it. A row is sized
        to the full compute grid (comfortably above any real reader count); the op validates the
        row is wide enough for its num_rs_readers.
        """
        if self._mm_credit_counters_buffer is None:
            grid = self.mesh_device.compute_with_storage_grid_size()
            slots = grid.x * grid.y
            self._mm_credit_counters_buffer = ttnn.allocate_tensor_on_device(
                ttnn.Shape([slots, slots]),
                ttnn.uint32,
                ttnn.ROW_MAJOR_LAYOUT,
                self.mesh_device,
                ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.L1,
                    ttnn.ShardSpec(self.ccl_cores, [1, slots], ttnn.ShardOrientation.ROW_MAJOR),
                ),
            )
        return self._mm_credit_counters_buffer

    def get_exp_ring_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for exp ring joint SDPA operations.

        Args:
            mesh_axis: The mesh axis (0 or 1) to get semaphores for

        Returns:
            List of num_links semaphores for the current ping pong cycle
        """
        cur_idx = self.exp_ring_ping_pong_idx[mesh_axis]
        n_sems = self.num_links
        self.exp_ring_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.exp_ring_ping_pong_semaphores[mesh_axis][cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_np_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for standalone neighbor pad operations.
        """
        cur_idx = self.np_ping_pong_idx[mesh_axis]
        n_sems = 1
        self.np_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.np_ping_pong_semaphores[mesh_axis][cur_idx]

    def _make_semaphore_pool(self, n_sems):
        """Allocate a per-axis bank of `n_sems` global semaphores."""
        return {
            axis: [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(n_sems)]
            for axis in (0, 1)
        }

    def get_np_fused_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for fused NP+Conv3d operations (separate pool from standalone NP).
        """
        if self.np_fused_ping_pong_semaphores is None:
            self.np_fused_ping_pong_semaphores = self._make_semaphore_pool(self._np_fused_n_sems)
        cur_idx = self.np_fused_ping_pong_idx[mesh_axis]
        self.np_fused_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.np_fused_ping_pong_semaphores[mesh_axis][cur_idx]

    def get_barrier_fused_semaphore(self, mesh_axis):
        """Get barrier semaphore for fused NP+Conv3d (separate pool from standalone NP)."""
        if self.barrier_fused_semaphores is None:
            self.barrier_fused_semaphores = self._make_semaphore_pool(self._barrier_fused_n_sems)
        cur_idx = self.barrier_fused_idx[mesh_axis]
        self.barrier_fused_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.barrier_fused_semaphores[mesh_axis][cur_idx]

    def get_sr_ping_pong_semaphore(self, mesh_axis):
        """
        Get semaphores for slice reshard operations.
        """
        cur_idx = self.sr_ping_pong_idx[mesh_axis]
        n_sems = 1
        self.sr_ping_pong_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.sr_ping_pong_semaphores[mesh_axis][cur_idx]

    def get_np_region_progress_semaphores(self, mesh_axis):
        """Get the 4*num_links per-(region,link) progress sems (static, single bank), indexed [region*num_links + link]."""
        if self.np_region_progress_semaphores is None:
            self.np_region_progress_semaphores = self._make_semaphore_pool(self._np_region_n_sems)
        return self.np_region_progress_semaphores[mesh_axis]

    def get_np_halo_buffer(self, input_shape, dim, padding, dtype=ttnn.bfloat16, dim2=None, padding2=0):
        """
        Get or create a ping-pong compact halo buffer for fabric-only NeighborPad.
        Handles H halo and optionally W halo.

        Layout: [H-top | H-bot | W-left | W-right] where H sections are
        outer_dim × padding_h × W_dev sticks, and W sections are
        outer_dim × padding_w × (H_dev + 2*padding_h) sticks (extended for corner fix).
        """
        import torch

        outer_dim_size = 1
        for d in range(dim):
            outer_dim_size *= input_shape[d]
        # H sticks per halo row = product of dims after dim (excluding last C dim)
        h_sticks = 1
        for d in range(dim + 1, len(input_shape) - 1):
            h_sticks *= input_shape[d]
        # W sticks per halo col = H_dev + 2*padding_h (extended to include H-padded rows for corner fix)
        w_sticks = (input_shape[dim] + 2 * padding) if dim2 is not None else 0

        h_halo_total = outer_dim_size * 2 * padding * h_sticks
        w_halo_total = outer_dim_size * 2 * padding2 * w_sticks if dim2 is not None else 0
        total_sticks = h_halo_total + w_halo_total
        # Each "stick" = C channels × 2 bytes (BF16)
        C = input_shape[-1]  # channel dimension

        cache_key = ("np_halo", tuple(input_shape), dim, padding, dim2, padding2, dtype)
        if cache_key not in self._ping_pong_buffer_cache:
            bufs = []
            for _ in range(2):
                buf = ttnn.from_torch(
                    torch.zeros([total_sticks, C], dtype=torch.bfloat16),
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    dtype=dtype,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    device=self.mesh_device,
                )
                bufs.append(buf)
            self._ping_pong_buffer_cache[cache_key] = bufs
            self._ping_pong_buffer_indices[cache_key] = 0

        cur = self._ping_pong_buffer_indices[cache_key]
        self._ping_pong_buffer_indices[cache_key] = 1 - cur
        return self._ping_pong_entry(cache_key)[cur]

    def neighbor_pad_halo_only(
        self,
        tensor: ttnn.Tensor,
        *,
        dims: list,
        pad_left: list,
        pad_right: list,
        axes: list,
        neighbor_sems: list,
        num_links: list,
        padding_mode: str = "zeros",
        input_pad_h: int = 0,
        input_pad_w: int = 0,
        padded_output: ttnn.Tensor = None,
    ) -> ttnn.Tensor:
        """Fill and return the compact [H-top|H-bot|W-left|W-right] halo buffer via the standalone
        neighbor_pad_halo op. Pair with ttnn.experimental.conv3d(halo_buffer=...) for the two-dispatch
        halo-aware path (no full-pad interior copy). Halo-only variant of the neighbor-pad exchange.

        input_pad_h/w > 0: `tensor` is a padded [.,H+2*ipad_h,W+2*ipad_w,C] buffer; exchange the halo of
        its INTERIOR (copy-free path). The compact buffer is sized for the interior dims.

        padded_output: fused mode — the op ALSO copies the interior (tensor -> padded_output) on free
        cores CONCURRENTLY with the fabric exchange. Returns the compact buffer (still needed for the
        border scatter); the padded interior is filled as a side effect."""
        barrier_sem = self.get_barrier_semaphore(axes[0])
        dim2 = dims[1] if len(dims) > 1 else None
        padding2 = pad_left[1] if dim2 is not None else 0
        # Compact buffer is sized from the INTERIOR shape (input_pad strips the padded border).
        halo_shape = list(tensor.shape)
        if input_pad_h:
            halo_shape[dims[0]] -= 2 * input_pad_h
        if input_pad_w and dim2 is not None:
            halo_shape[dim2] -= 2 * input_pad_w
        halo_buf = self.get_np_halo_buffer(
            halo_shape, dims[0], pad_left[0], dtype=tensor.get_dtype(), dim2=dim2, padding2=padding2
        )
        pw = pad_left[1] if dim2 is not None and len(pad_left) > 1 else 0
        w_sem = neighbor_sems[1] if len(neighbor_sems) > 1 else neighbor_sems[0]
        np_pad2_left = pad_left[1] if dim2 is not None and len(pad_left) > 1 else 0
        np_pad2_right = pad_right[1] if dim2 is not None and len(pad_right) > 1 else 0
        np_pad_dim2_val = dim2 if dim2 is not None else 0
        np_pad2_cluster_axis_val = axes[1] if dim2 is not None and len(axes) > 1 else 0
        np_pad2_num_links = num_links[1] if dim2 is not None and len(num_links) > 1 else 1
        ttnn.experimental.neighbor_pad_halo(
            tensor,
            halo_buf,
            np_padding_h=pad_left[0],
            np_padding_w=pw,
            np_cluster_axis=axes[0],
            np_num_links=num_links[0],
            np_topology=self.get_topology(axes[0]),
            h_neighbor_semaphore=neighbor_sems[0],
            barrier_semaphore=barrier_sem,
            w_neighbor_semaphore=w_sem,
            np_pad_dim2=np_pad_dim2_val,
            np_pad2_left=np_pad2_left,
            np_pad2_right=np_pad2_right,
            np_pad2_cluster_axis=np_pad2_cluster_axis_val,
            np_pad2_num_links=np_pad2_num_links,
            padding_mode=padding_mode,
            input_pad_h=input_pad_h,
            input_pad_w=input_pad_w,
            padded_output=padded_output,
        )
        return halo_buf

    def neighbor_pad_halo_scatter(
        self,
        tensor: ttnn.Tensor,
        *,
        dims: list,
        pad_left: list,
        pad_right: list,
        axes: list,
        neighbor_sems: list,
        num_links: list,
        padding_mode: str = "zeros",
        input_pad_h: int = 0,
        input_pad_w: int = 0,
        border_only: bool = False,
    ) -> ttnn.Tensor:
        """Fused halo op: fabric halo exchange (into the compact buffer) then local scatter into a padded
        [.,H+2pH,W+2pW,C] buffer, returned ready for a plain (pad=0) conv3d. Folds neighbor_pad_halo_only
        + halo_scatter into one call.

        border_only: `tensor` already carries a padded interior (previous conv's padded output), so only
        the border is written in place (copy-free). Otherwise (repack) the padded buffer is allocated and
        the interior copy is FUSED into the exchange op (runs concurrently on free cores), then the border
        is scattered — overlapping the interior copy with the fabric transport instead of serializing it."""
        pH = pad_left[0]
        pW = pad_left[1] if len(pad_left) > 1 else 0
        if border_only:
            compact = self.neighbor_pad_halo_only(
                tensor,
                dims=dims,
                pad_left=pad_left,
                pad_right=pad_right,
                axes=axes,
                neighbor_sems=neighbor_sems,
                num_links=num_links,
                padding_mode=padding_mode,
                input_pad_h=input_pad_h,
                input_pad_w=input_pad_w,
            )
            return ttnn.experimental.halo_scatter(compact, tensor, np_padding_h=pH, np_padding_w=pW, border_only=True)

        # Repack: allocate the padded output; the exchange op copies the interior into it concurrently.
        padded = self.get_np_ping_pong_buffer(list(tensor.shape), dims, pad_left, pad_right, dtype=tensor.get_dtype())
        compact = self.neighbor_pad_halo_only(
            tensor,
            dims=dims,
            pad_left=pad_left,
            pad_right=pad_right,
            axes=axes,
            neighbor_sems=neighbor_sems,
            num_links=num_links,
            padding_mode=padding_mode,
            input_pad_h=input_pad_h,
            input_pad_w=input_pad_w,
            padded_output=padded,
        )
        return ttnn.experimental.halo_scatter(compact, padded, np_padding_h=pH, np_padding_w=pW, border_only=True)

    def get_barrier_semaphore(self, mesh_axis):
        """
        Get semaphore for barrier operations.
        """
        cur_idx = self.barrier_idx[mesh_axis]
        n_sems = 1
        self.barrier_idx[mesh_axis] = (cur_idx + 1) % 2
        return self.barrier_semaphores[mesh_axis][cur_idx]

    def get_np_ping_pong_buffer(
        self, input_shape, dims, pad_left, pad_right, dtype=ttnn.bfloat16, t_front_pad: int = 0, device_synchronize=True
    ):
        """
        Get or create ping pong buffers for neighbor pad operations.
        Caches buffers based on output shape and dtype.

        Args:
            input_shape: Input tensor shape
            dims: List of dimensions being padded
            pad_left: List of left padding amounts per dim
            pad_right: List of right padding amounts per dim
            dtype: Tensor dtype
            t_front_pad: Number of T-front zero frames to prepend (fused T-causal padding)

        Returns:
            Current ping pong buffer (alternates between two buffers)
        """
        output_shape = list(input_shape)
        for i, dim in enumerate(dims):
            output_shape[dim] += pad_left[i] + pad_right[i]
        if t_front_pad > 0:
            output_shape[dims[0] - 1] += t_front_pad

        cache_key = ("np", tuple(output_shape), dtype)

        if cache_key not in self._ping_pong_buffer_cache:
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)
            buffers = []
            for _ in range(2):
                # neighbor_pad relies on zeroed boundary-pad regions, so this buffer
                # must be zero-initialized.
                output_buffer = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(output_shape),
                    dtype,
                    ttnn.ROW_MAJOR_LAYOUT,
                    self.mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                ttnn.fill(output_buffer, 0.0, output_tensor=output_buffer)
                buffers.append(output_buffer)

            self._ping_pong_buffer_cache[cache_key] = buffers
            self._ping_pong_buffer_indices[cache_key] = 0
            if device_synchronize:
                ttnn.synchronize_device(self.mesh_device)

        current_idx = self._ping_pong_buffer_indices[cache_key]
        self._ping_pong_buffer_indices[cache_key] = 1 - current_idx

        return self._ping_pong_entry(cache_key)[current_idx]

    def neighbor_pad_persistent_buffer(
        self,
        tensor: ttnn.Tensor,
        /,
        *,
        dims: list,
        pad_left: list,
        pad_right: list,
        padding_mode: str,
        axes: list,
        neighbor_sems: list,
        num_links: list,
        logical_h: int = 0,
        t_front_pad: int = 0,
    ) -> ttnn.Tensor:
        """
        Helper function to neighbor-pad a tensor with a persistent output buffer.
        """
        return self.neighbor_pad(
            tensor,
            dims=dims,
            pad_left=pad_left,
            pad_right=pad_right,
            padding_mode=padding_mode,
            axes=axes,
            neighbor_sems=neighbor_sems,
            num_links=num_links,
            use_persistent_buffer=True,
            logical_h=logical_h,
            t_front_pad=t_front_pad,
        )

    def neighbor_pad(
        self,
        tensor: ttnn.Tensor,
        /,
        *,
        dims: list,
        pad_left: list,
        pad_right: list,
        padding_mode: str,
        axes: list,
        neighbor_sems: list,
        num_links: list,
        use_persistent_buffer: bool = False,
        logical_h: int = 0,
        t_front_pad: int = 0,
        runtime_shapes: bool = False,
    ) -> ttnn.Tensor:
        barrier_sem = self.get_barrier_semaphore(axes[0])

        persistent_buf = None
        if use_persistent_buffer:
            persistent_buf = self.get_np_ping_pong_buffer(
                tensor.shape, dims, pad_left, pad_right, dtype=tensor.get_dtype(), t_front_pad=t_front_pad
            )

        # Always Linear: the op resolves neighbours as a line, but sizes its startup-barrier multicast
        # from this argument, and under Ring the edge shards never reach the barrier count (deadlock).
        return ttnn.experimental.neighbor_pad_async(
            tensor,
            dims,
            pad_left,
            pad_right,
            padding_mode,
            axes,
            neighbor_sems,
            [barrier_sem],
            num_links=num_links,
            topology=ttnn.Topology.Linear,
            persistent_output_buffer=persistent_buf,
            logical_h=logical_h,
            t_front_pad=t_front_pad,
            runtime_shapes=runtime_shapes,
        )

    def reset_global_semaphores(self):
        """Reset all global semaphores to 0"""
        for axis in [0, 1]:
            for sem in self.np_ping_pong_semaphores[axis]:
                ttnn.reset_global_semaphore_value(sem, 0)
            for sem in self.sr_ping_pong_semaphores[axis]:
                ttnn.reset_global_semaphore_value(sem, 0)
            for sem in self.rs_ping_pong_semaphores[axis]:
                ttnn.reset_global_semaphore_value(sem, 0)
            for sem in self.ag_ping_pong_semaphores[axis]:
                ttnn.reset_global_semaphore_value(sem, 0)
            # Lazily-allocated fused NP+Conv3d pools; skipped entirely until something asks for them.
            for pool in (
                self.np_fused_ping_pong_semaphores,
                self.barrier_fused_semaphores,
                self.np_region_progress_semaphores,
            ):
                if pool is not None:
                    for sem in pool[axis]:
                        ttnn.reset_global_semaphore_value(sem, 0)

    def all_gather_persistent_buffer(
        self, tensor: ttnn.Tensor, /, *, dim: int, mesh_axis: int | None, use_hyperparams: bool = False
    ) -> ttnn.Tensor:
        """
        Helper function to all-gather a tensor with a persistent output buffer.
        """
        return self.all_gather(
            tensor,
            dim=dim,
            mesh_axis=mesh_axis,
            use_hyperparams=use_hyperparams,
            use_persistent_buffer=True,
        )

    def _usable(self, topology):
        # `topology` is a request. None: Ring on each axis the fabric wraps, else Linear. Linear and Mesh: Linear on
        # every axis. Ring and Torus: Ring on each axis that wraps, with a warning for an axis that doesn't, and an
        # error if none does. Mesh and Torus need a 2-D fabric.
        if topology is not None and topology not in _REQUESTS:
            raise ValueError(f"CCLManager can't take topology {topology}")
        fabric = ttnn.get_fabric_config(self.mesh_device)
        shape = self.mesh_device.shape
        axes = range(shape.dims())
        wraps = [ttnn.get_axis_topology(self.mesh_device, fabric, axis) for axis in axes]
        if topology is None:
            return wraps
        if topology in (ttnn.Topology.Mesh, ttnn.Topology.Torus) and fabric not in _2D_FABRICS:
            raise ValueError(f"CCLManager can't run {topology}: it needs a 2-D fabric, got {fabric}")
        if topology in (ttnn.Topology.Linear, ttnn.Topology.Mesh):
            return [ttnn.Topology.Linear for _ in axes]
        open_axes = [axis for axis in axes if shape[axis] > 1 and wraps[axis] != ttnn.Topology.Ring]
        if open_axes and ttnn.Topology.Ring not in wraps:
            raise ValueError(f"CCLManager can't run {topology}: no axis of mesh {shape} wraps under {fabric}")
        if open_axes:
            logger.warning(
                f"CCLManager runs {topology} as {wraps}: mesh axis {open_axes} of {shape} doesn't wrap under {fabric}"
            )
        return wraps

    def _pair_ring(self, op, mesh_axis):
        # A 2-device reduce-scatter runs Ring (the strided and fused matmul ones send the neighbour both ways, each
        # direction on its own links, so the pair needs two); other ops have no 2-device ring.
        return op == CCLOp.REDUCE_SCATTER and self.mesh_device.shape[mesh_axis] == 2 and self._pair_links(mesh_axis) > 0

    def _pair_links(self, mesh_axis):
        # Links each way on a 2-device ring: half the pair's, at most num_links (a control-plane query, so cached).
        if mesh_axis not in self._pair_link_counts:
            fabric_off = ttnn.get_fabric_config(self.mesh_device) == ttnn.FabricConfig.DISABLED
            links = 0 if fabric_off else ttnn.get_num_links(self.mesh_device, mesh_axis) // 2
            self._pair_link_counts[mesh_axis] = min(self.num_links, links)
        return self._pair_link_counts[mesh_axis]

    def set_topology(self, op, topology, mesh_axis):
        pair_ring = topology == ttnn.Topology.Ring and self._pair_ring(op, mesh_axis)
        if not pair_ring and self._usable(None if topology == ttnn.Topology.Ring else topology)[mesh_axis] != topology:
            raise ValueError(f"{op} can't run {topology} on mesh axis {mesh_axis}")
        self._op_topologies[op, mesh_axis] = topology

    def get_topology(self, mesh_axis, op=None):
        if (op, mesh_axis) in self._op_topologies:
            return self._op_topologies[op, mesh_axis]
        if not self._linear_request and self._pair_ring(op, mesh_axis):
            return ttnn.Topology.Ring
        return self._topologies[mesh_axis]

    def get_num_links(self, mesh_axis, op=None):
        if self._pair_ring(op, mesh_axis) and self.get_topology(mesh_axis, op) == ttnn.Topology.Ring:
            return self._pair_links(mesh_axis)
        return self.num_links

    def _minimal_rs_topology(self, mesh_axis):
        # reduce_scatter_minimal_async has no 2-device ring: it runs Linear on a pair.
        if self.mesh_device.shape[mesh_axis] == 2:
            return ttnn.Topology.Linear
        return self.get_topology(mesh_axis, CCLOp.REDUCE_SCATTER)

    def all_gather(
        self,
        tensor: ttnn.Tensor,
        /,
        *,
        dim: int,
        mesh_axis: int | None,
        use_hyperparams: bool,
        use_persistent_buffer: bool = False,
        num_workers_per_link: int | None = None,
        hyperparam_rows: int | None = None,
    ) -> ttnn.Tensor:
        """`num_workers_per_link` pins the op's worker count (else it is picked from the output byte count).
        `hyperparam_rows` picks the hyperparameters for that row count instead of the tensor's, so every length
        up to it runs one program."""
        if mesh_axis is None or self.mesh_device.shape[mesh_axis] == 1:
            return tensor

        shape = tuple(tensor.shape)
        rank = len(shape)
        if dim < 0:
            dim += rank

        # all_gather_async currently supports tensors of rank 4 only
        if rank < 4:
            shape = (1,) * (4 - rank) + shape
            tensor = ttnn.reshape(tensor, list(shape))
            dim += 4 - rank

        params = self.get_ag_hyperparams(shape, rows=hyperparam_rows) if use_hyperparams else {}
        if num_workers_per_link is not None:
            params["num_workers_per_link"] = num_workers_per_link

        tensor = ttnn.experimental.all_gather_async(
            tensor,
            persistent_output_buffer=(
                self.get_ag_ping_pong_buffer(shape, dim, mesh_axis, dtype=tensor.get_dtype())
                if use_persistent_buffer
                else None
            ),
            barrier_semaphore=self.get_barrier_semaphore(mesh_axis) if not use_persistent_buffer else None,
            dim=dim,
            multi_device_global_semaphore=self.get_ag_ping_pong_semaphore(mesh_axis),
            num_links=self.num_links,
            topology=self.get_topology(mesh_axis),
            cluster_axis=mesh_axis,
            **params,
        )

        if rank < 4:
            tensor = ttnn.reshape(tensor, list(tuple(tensor.shape)[4 - rank :]))

        return tensor

    def reduce_scatter_persistent_buffer(
        self, tensor: ttnn.Tensor, /, *, dim: int, mesh_axis: int | None
    ) -> ttnn.Tensor:
        self.reduce_scatter(tensor, dim=dim, mesh_axis=mesh_axis, use_persistent_buffer=True)

    def reduce_scatter(
        self,
        tensor: ttnn.Tensor,
        /,
        *,
        dim: int,
        mesh_axis: int | None,
        use_persistent_buffer: bool = False,
        rows: int | None = None,
    ) -> ttnn.Tensor:
        """`rows`, with `use_persistent_buffer` on the line topology, gives the
        op one persistent intermediate for every row count up to it and lets it
        allocate its output per call, so varying row counts keep no buffers per
        shape. Elsewhere it is ignored."""
        if mesh_axis is None or self.mesh_device.shape[mesh_axis] == 1:
            return tensor

        shape = tuple(tensor.shape)
        rank = len(shape)
        if dim < 0:
            dim += rank

        if rank < 4:
            shape = (1,) * (4 - rank) + shape
            tensor = ttnn.reshape(tensor, list(shape))
            dim += 4 - rank

        if use_persistent_buffer and rows is not None and self._minimal_rs_topology(mesh_axis) == ttnn.Topology.Linear:
            intermediate, _ = self.get_rs_ping_pong_buffer(shape, dim, mesh_axis, return_output_buffer=False, rows=rows)
            persistent_output_buffers = [intermediate]
        elif use_persistent_buffer:
            persistent_output_buffers = self.get_rs_ping_pong_buffer(shape, dim, mesh_axis)
        else:
            persistent_output_buffers = None
        # The op allocates the buffers it is not given, which needs the start
        # barrier.
        allocates = persistent_output_buffers is None or len(persistent_output_buffers) < 2

        tensor = ttnn.experimental.reduce_scatter_minimal_async(
            tensor,
            persistent_output_buffers=persistent_output_buffers,
            barrier_semaphore=self.get_barrier_semaphore(mesh_axis) if allocates else None,
            dim=dim,
            multi_device_global_semaphore=self.get_rs_ping_pong_semaphore(mesh_axis),
            num_links=self.num_links,
            memory_config=ttnn.MemoryConfig(buffer_type=ttnn.BufferType.DRAM),
            topology=self._minimal_rs_topology(mesh_axis),
            cluster_axis=mesh_axis,
            **self.get_rs_hyperparams(shape),
        )

        if rank < 4:
            tensor = ttnn.reshape(tensor, list(tuple(tensor.shape)[4 - rank :]))

        return tensor

    def get_ag_hyperparams(self, shape, rows=None):
        if (shape[2] if rows is None else rows) >= AG_LARGE_ROWS:
            return {
                "chunks_per_sync": 16,
                "num_workers_per_link": 3,
                "num_buffers_per_channel": 2,
            }
        else:
            return {
                "chunks_per_sync": 10,
                "num_workers_per_link": 2,
                "num_buffers_per_channel": 2,
            }

    def get_rs_hyperparams(self, shape):
        return {
            "chunks_per_sync": 2,
            "num_workers_per_link": 2,
            "num_buffers_per_channel": 2,
        }

    # TODO: Merge with utils.tensor.to_torch
    def device_to_host(
        self, tensor: ttnn.Tensor, mesh_dims: list[int], use_persistent_buffer: bool = True
    ) -> torch.Tensor:
        """Move a ttnn device tensor to a torch host tensor.
        Args:
            tensor: The ttnn tensor to move to host
            mesh_dims: The dimension to gather per mesh axis. use None to skip gathering for that mesh axis. e.g [None,2] will gather along the second dimension for the mesh axis 1.
            use_persistent_buffer: Whether to use a persistent buffer for the all gather operation.
        Returns:
            The torch host tensor
        """
        device_tensor = ttnn.to_layout(tensor, ttnn.TILE_LAYOUT)  # Workaround for bug in Row Major layout
        for mesh_axis, mesh_dim in enumerate(mesh_dims):
            if mesh_dim is not None:
                device_tensor = self.all_gather(
                    device_tensor,
                    dim=mesh_dim,
                    mesh_axis=mesh_axis,
                    use_hyperparams=True,
                    use_persistent_buffer=use_persistent_buffer,
                )
        return local_device_to_torch(device_tensor)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GPT-OSS CCL manager. Mirrors ``minimax_m3/tt/ccl.py``.

Owns the CCL sub-device, the reduce-scatter / all-gather ping-pong semaphores, the barrier
semaphores, the three ring-attention semaphores, the reusable ring-gather scratch buffers and the
fused distributed RMSNorm's semaphore / stats buffer pairs. The attention + MoE modules take a
``CCLManager`` and pull semaphores / buffers from it per call, so all persistent CCL state is
allocated ONCE here (not per layer / per chunk).
"""

import torch

import ttnn


class CCLManager:
    def __init__(self, mesh_device, num_links, topology=ttnn.Topology.Ring):
        self.mesh_device = mesh_device
        self.num_links = num_links
        self.topology = topology

        # Cache for ping pong buffers: key = (shape_tuple, dim, mesh_axis), value = [buffer1, buffer2]
        self._ping_pong_buffer_cache = {}
        self._ping_pong_buffer_indices = {}

        # Persistent ring-gather scratch buffers for ring SDPA, allocated once and reused across
        # every layer/chunk (key -> tensor). See get_ring_gather_buffer.
        self._ring_gather_buffers = {}

        # Fused RMSNorm (semaphores, stats) pairs per input geometry.
        self._fused_rmsnorm_resources = {}

        # Setup semaphores
        self._init_subdevice()

        # Initialize semaphores for reduce scatter and all gather
        self._init_semaphores()
        self.rs_ping_pong_idx = 0
        self.ag_ping_pong_idx = 0
        self.barrier_idx = 0

    def _init_subdevice(self):
        # Use the REAL device compute grid (Blackhole is wider than 8x8). The ring-attention CCL offset
        # and the ring SDPA program grid must both derive from this same grid, else the op's
        # ccl_core_grid_offset.x >= sdpa_grid.x assert fails. Matches deepseek_v3_d_p tt_ccl.
        compute_grid_size = self.mesh_device.compute_with_storage_grid_size()
        self.compute_grid_size = compute_grid_size
        self.ccl_cores = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(compute_grid_size.x - 1, compute_grid_size.y - 1))}
        )

        _worker_sub_device = ttnn.SubDevice(
            [
                self.ccl_cores,
            ]
        )
        self.ccl_sub_device_id = ttnn.SubDeviceId(0)

        # Ring-attention CCL workers live in the LAST compute column; ring SDPA compute uses the
        # remaining columns (the op requires CCL and SDPA cores to be non-overlapping). Mirrors
        # deepseek_v3_d_p tt_ccl.ring_attention_ccl_core_grid_offset = (grid.x - 1, 0). Used by the
        # SP dense-attention ring path (swapped in behind attention/prefill.py's SP seam at P6).
        self.ring_attention_ccl_core_grid_offset = (compute_grid_size.x - 1, 0)

    def _init_semaphores(self):
        # Initialize semaphores for reduce scatter ping pong
        rs_n_sems = 3 * 2  # 3 semaphores * 2 for ping pong
        self.rs_ping_pong_semaphores = [
            ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(rs_n_sems)
        ]

        # Initialize semaphores for all gather ping pong
        ag_n_sems = 2 * 2  # 2 semaphores * 2 for ping pong (2 buffers)
        self.ag_ping_pong_semaphores = [
            ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(ag_n_sems)
        ]

        # Initialize barrier semaphores
        barrier_ns_sems = 2 * 1
        self.barrier_semaphore = [
            ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(barrier_ns_sems)
        ]

        # Ring-attention semaphores: forward/backward all-gather plus a dedicated halo semaphore.
        # The third counter isolates sliding-window halo signaling from the all-gather protocols.
        self.ring_attention_ccl_semaphore_handles = [
            ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0) for _ in range(3)
        ]

    def get_rs_ping_pong_semaphore(self):
        """Get semaphores for reduce scatter ping pong operations (3 per cycle)."""
        cur_idx = self.rs_ping_pong_idx
        n_sems = 3
        self.rs_ping_pong_idx = (cur_idx + 1) % 2
        return self.rs_ping_pong_semaphores[cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_ag_ping_pong_semaphore(self):
        """Get semaphores for all gather ping pong operations (2 per cycle)."""
        cur_idx = self.ag_ping_pong_idx
        n_sems = 2
        self.ag_ping_pong_idx = (cur_idx + 1) % 2
        return self.ag_ping_pong_semaphores[cur_idx * n_sems : (cur_idx + 1) * n_sems]

    def get_barrier_semaphore(self):
        """Get semaphores for barrier operations."""
        cur_idx = self.barrier_idx
        self.barrier_idx = (cur_idx + 1) % 2
        return self.barrier_semaphore[cur_idx]

    def get_ring_gather_buffer(self, key, n_kv, seq, head_dim, dtype):
        """Persistent ring-gather scratch for the ring SDPA — allocated ONCE and reused across every
        layer/chunk (replaces the per-call ``from_torch(zeros)`` that churned host + DRAM on every
        dense attention). The op treats it as pure scratch: it fills the gathered region and masks the
        invalid tail, so reuse without re-zeroing is safe (matches DeepSeek's shared ring buffers).
        ``key`` separates buffers that are live simultaneously (e.g. ``"k"`` vs ``"v"`` in one op call);
        shape/dtype key the rest. Heads shard on the TP cols, seq replicated across the SP rows
        (dims=[None, 1]) — the layout the ring op reconstructs into.
        """
        cache_key = (key, n_kv, seq, head_dim, str(dtype))
        if cache_key not in self._ring_gather_buffers:
            rows, cols = tuple(self.mesh_device.shape)
            self._ring_gather_buffers[cache_key] = ttnn.from_torch(
                torch.zeros(1, n_kv, seq, head_dim),
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=(rows, cols), dims=[None, 1]),
            )
        return self._ring_gather_buffers[cache_key]

    def get_fused_rmsnorm_resources(self, x, cluster_axis):
        """The two (semaphores, stats buffer) pairs of ``dit_fused_distributed_rmsnorm`` for ``x``'s geometry.

        Created on first use, so a traced caller preallocates them first (``preallocate_fused_rmsnorm_resources``).
        Mirrors deepseek_v3_d_p TT_CCL's fused RMSNorm entry; the caller picks the pair."""
        key = (tuple(x.shape), tuple(x.padded_shape), x.dtype, cluster_axis)
        pairs = self._fused_rmsnorm_resources.get(key)
        if pairs is None:
            pairs = [
                (
                    [ttnn.create_global_semaphore(self.mesh_device, self.ccl_cores, 0)],
                    ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer(
                        x, cluster_axis, self.mesh_device, num_links=self.num_links
                    ),
                )
                for _ in range(2)
            ]
            # Every chip zeroes its semaphores before any peer increments them.
            ttnn.synchronize_device(self.mesh_device)
            self._fused_rmsnorm_resources[key] = pairs
        return pairs

    def preallocate_fused_rmsnorm_resources(self, shape, dtype, cluster_axis):
        """Create the fused RMSNorm pairs for a DRAM TILE input of ``shape`` before any forward or trace capture."""
        x = ttnn.empty(
            shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self.get_fused_rmsnorm_resources(x, cluster_axis)
        ttnn.deallocate(x)

    def reset_global_semaphores(self):
        """Reset the reduce-scatter / all-gather ping-pong semaphores to 0.

        NOTE: this deliberately does NOT reset the barrier or ring-attention semaphores this manager
        also allocates. One-shot prefill never reuses a CCLManager across runs, so those never carry
        stale state today. TODO(P5): reset them here too once multi-run / chunked prefill reuses a
        single CCLManager across prefill calls."""
        for sem in self.rs_ping_pong_semaphores:
            ttnn.reset_global_semaphore_value(sem, 0)
        for sem in self.ag_ping_pong_semaphores:
            ttnn.reset_global_semaphore_value(sem, 0)

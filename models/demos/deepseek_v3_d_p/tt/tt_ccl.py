# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Optional

from loguru import logger

import ttnn

# NOTE: This file is forked from models/common/tt_ccl.py
#       This is done to include logic for divifing the grid of cores for ring attention
#       One col is taken for the CCL communication of the op

# =============================================================================
# CCL tuning defaults - shared by every TT_CCL user
# =============================================================================

# Default number of chunks per synchronization barrier in CCL operations.
# Higher values reduce sync overhead but increase latency per chunk.
CCL_CHUNKS_PER_SYNC = 10

# Default number of worker threads per Ethernet link for CCL operations.
CCL_NUM_WORKERS_PER_LINK = 2

# Default number of double-buffered channels per CCL link.
CCL_NUM_BUFFERS_PER_CHANNEL = 2

# =============================================================================
# TT_CCL cache - one instance per mesh_device (semaphores are hardware resources)
# =============================================================================


_tt_ccl_cache: dict[int, "TT_CCL"] = {}


@dataclass(frozen=True)
class SparseMlaOverlapResources:
    profile: str
    manager_id: object
    topk_subdevice_id: ttnn.SubDeviceId
    gather_subdevice_id: ttnn.SubDeviceId
    topk_core_grid: ttnn.CoreRangeSet
    gather_core_grid: ttnn.CoreRangeSet
    ready_semaphore: object
    data_valid_semaphore: object


# Tensix grid each profile requires. Every profile gives the KV gather the worker row right below the Ethernet row
# (logical row 0, the full width) and top-k the other nine rows. Blackhole has all its Ethernet cores in one row and
# harvests only columns, so that row holds a core directly below every Ethernet core on every chip,
# whichever links the fabric routes through: the fabric CCL senders sit one NoC hop from their links. A column strip
# (the previous 80/40 split) forced them across the chip (QuietBox, standalone: 1.7-2x slower KV gather).
_SPARSE_MLA_OVERLAP_PROFILE_GRIDS = {
    "loudbox_rows1": (12, 10),
    "qb2_rows1": (11, 10),
}
# A Galaxy has the LoudBox's 12x10 grid, so it takes the same profile.
_SPARSE_MLA_OVERLAP_PROFILE_ALIASES = {"galaxy_rows1": "loudbox_rows1"}
_SPARSE_MLA_OVERLAP_GATHER_ROWS = 1


def attention_and_communication_grids(grid) -> tuple[ttnn.CoreRangeSet, ttnn.CoreRangeSet]:
    """Reserve the worker row by Ethernet for communication and give attention the remaining rows."""
    rows = _SPARSE_MLA_OVERLAP_GATHER_ROWS

    def rectangle(first, last):
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, first), ttnn.CoreCoord(grid.x - 1, last))])

    return rectangle(rows, grid.y - 1), rectangle(0, rows - 1)


def get_tt_ccl(mesh_device: ttnn.MeshDevice) -> "TT_CCL":
    """Get or create TT_CCL for mesh_device (cached per device id)."""
    mesh_id = mesh_device.id()
    if mesh_id not in _tt_ccl_cache:
        _tt_ccl_cache[mesh_id] = TT_CCL(mesh_device)
    return _tt_ccl_cache[mesh_id]


def clear_tt_ccl_cache():
    """Release registered sparse-MLA managers, then clear the cache (for testing)."""
    for tt_ccl in _tt_ccl_cache.values():
        tt_ccl.release_sparse_mla_overlap_manager()
        tt_ccl.all_to_all_matmul_semaphore = None
        tt_ccl.indexer_fused_semaphore = None
        if tt_ccl.sparse_kv_dispatch_planner is not None:
            tt_ccl.sparse_kv_dispatch_planner.release()
    _tt_ccl_cache.clear()


# =============================================================================
# TT_CCL class
# =============================================================================


def create_global_semaphores(mesh_device, cores, initial_value):
    # create global semaphore handles
    ccl_semaphore_handles = [ttnn.create_global_semaphore(mesh_device, cores, initial_value) for _ in range(2)]
    return ccl_semaphore_handles


class TT_CCL:
    def __init__(
        self,
        mesh_device,
    ):
        self.mesh_device = mesh_device
        full_compute_grid = self.mesh_device.compute_with_storage_grid_size()
        self.sub_device_crs = ttnn.CoreRangeSet(
            {
                ttnn.CoreRange(
                    ttnn.CoreCoord(0, 0),
                    ttnn.CoreCoord(
                        full_compute_grid.x - 1,
                        full_compute_grid.y - 1,
                    ),
                )
            }
        )

        self.ring_attention_ccl_core_grid_offset = (full_compute_grid.x - 1, 0)

        # Reserve the same two L1 words up front. Sparse layers never use
        # dense ring attention. Assign each word to a single protocol for
        # the lifetime of this mesh, even when both models share it.
        self._unclaimed_attention_semaphores = create_global_semaphores(mesh_device, self.sub_device_crs, 0)

        self.barrier_semaphore_idx = [0, 0, 0]
        self.barrier_semaphore_handles = [[], [], []]

        self.ag_semaphores_idx = [0, 0, 0]
        self.ag_semaphore_handles = [[], [], []]

        self.rs_semaphores_idx = [0, 0, 0]
        self.rs_semaphore_handles = [[], [], []]

        # cluster-axis-0, cluster-axis-1, no-cluster-axis
        for i in range(3):
            # double buffered semaphores
            for _ in range(2):
                self.barrier_semaphore_handles[i].append(
                    ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0)
                )

                self.ag_semaphore_handles[i].append(
                    [ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0) for _ in range(2)]
                )

                self.rs_semaphore_handles[i].append(
                    [ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0) for _ in range(3)]
                )

        # Single, stable-address reduce_scatter INTERMEDIATE accumulator, shared by ALL layers'
        # shared experts. Giving the shared-expert reduce_scatter a persistent, fixed-address
        # intermediate (a) keeps it alive across the shared-expert||dispatch sub-device overlap so
        # the concurrent dispatch can't reuse its freed slot mid-flight, and (b) fixes the DRAM
        # layout every iteration so the op's fabric reduction order is identical -> bit-exact
        # determinism. One buffer for the whole model (layers share the shape and run sequentially)
        # keeps the memory cost flat. See TtSharedExpert.forward.
        # One per input shape (see get_shared_rs_intermediate).
        self.shared_rs_intermediates = {}

        # Keepalive for the shared-expert reduce_scatter INPUT (output_full). The overlapped
        # dispatch must not reuse this buffer's DRAM slot mid-flight, so it is held until the next
        # shared-expert forward. Stored here (one slot, shared across all layers that run
        # sequentially) rather than on each per-layer TtSharedExpert instance — a per-instance
        # reference would never be released (every layer object stays alive for the whole model),
        # leaking one RS input per layer. See set_shared_rs_input_keepalive / TtSharedExpert.forward.
        self.shared_rs_input_keepalive = None

        # Persistent ring-attention buffers shared by every layer's MLA, keyed by their shape
        # signature. One set for the whole model. See get_mla_ring_attention_buffers.
        self.mla_ring_attention_buffers: dict[tuple, dict] = {}

        # Persistent chunked-prefill (ring_mla) gathered-KV scratch buffers shared by every layer's
        # MLA, keyed by shape signature. See get_mla_chunked_kv_buffer.
        self.mla_chunked_kv_buffers: dict[tuple, "ttnn.Tensor"] = {}

        # Persistent sparse-MLA KV-prefix gather buffers shared by every layer's MLA, and the rows each must hold (the
        # most any layer reserved). See get_mla_sparse_kv_gather_buffer.
        self.mla_sparse_kv_gather_buffers: dict[tuple, "ttnn.Tensor"] = {}
        self.mla_sparse_kv_gather_rows: dict[tuple, int] = {}
        # Gather buffers a larger reservation replaced, kept for the traces captured with them.
        self.mla_sparse_kv_gather_outgrown: list["ttnn.Tensor"] = []

        # Persistent TP high-bandwidth all-gather outputs shared by MLA layers.  Their sequence
        # capacity is the fixed prefill chunk length, not the growing KV-cache length.
        self.mla_high_bw_all_gather_buffers: dict[tuple, "ttnn.Tensor"] = {}

        # Persistent ring-indexer gathered-K scratch buffers shared by every layer's DSA indexer,
        # keyed by shape signature. See get_indexer_ring_k_buffer.
        self.indexer_ring_k_buffers: dict[tuple, "ttnn.Tensor"] = {}

        # Shared across sequential norm layers. Semaphore and stats scratch must
        # alternate together to absorb inter-device skew at collective completion.
        # Sequential layers with the same geometry share two semaphore/stats pairs.
        # Keep resources alive until mesh teardown: traces may still reference them.
        self.fused_rmsnorm_resources: dict[tuple, dict] = {}

        # One model-wide sparse-MLA overlap manager and external high-BW-gather semaphore pair.
        # Full-indexer layers execute serially, so they reuse the same resources. The pair belongs
        # exclusively to the SP KV-prefix gather branch and is never shared with the TP index gather.
        self.sparse_mla_overlap_resources: SparseMlaOverlapResources | None = None
        # The pair itself, per profile, for the life of this TT_CCL (the mesh): releasing the overlap removes only its
        # sub-device manager. Cached gather programs keep their own references to the pair, so a pair created anew for
        # each model built on the mesh would leave the previous one pinned in L1_SMALL beside it.
        self.sparse_mla_overlap_semaphores: dict[str, tuple] = {}

        self.sparse_kv_dispatch_planner = None  # SparseKvDispatchPlanner, created on first use
        self.layer_shared = {}  # objects a model variant's layers share on this mesh; see get_layer_shared

        # ready/data_valid pair for the model's serial high_bw_all_gather calls; see get_mla_high_bw_gather_semaphores.
        self.mla_high_bw_gather_semaphores = None
        # ttnn.experimental.all_to_all_matmul's ready_semaphore; see get_all_to_all_matmul_semaphore.
        self.all_to_all_matmul_semaphore = None
        # ttnn.experimental.indexer_fused's ready_semaphore; see get_indexer_fused_semaphore.
        self.indexer_fused_semaphore = None

    def get_fused_rmsnorm_resources(self, x, weight, cluster_axis, num_links, memo=None, *, row_capacity=None):
        """Return the next (semaphores, stats) pair. A caller with fixed axis, links and capacity can
        pass a private [None, None, None] memo. Reusing it while the input spec and weight are unchanged
        avoids rebuilding the lookup key (~5 us per call)."""
        if memo is not None and memo[2] is weight and x.spec == memo[0]:
            resources = memo[1]
        else:
            resources = self._fused_rmsnorm_entry(x, weight, cluster_axis, num_links, row_capacity)
            if memo is not None:
                memo[0], memo[1], memo[2] = x.spec, resources, weight
        index = resources["next"]
        resources["next"] = 1 - index
        return resources["pairs"][index]

    def preallocate_fused_rmsnorm_resources(self, shape, dtype, weight, cluster_axis, num_links):
        """Create get_fused_rmsnorm_resources' entry for a TILE input of this shape, at model construction."""
        x = ttnn.empty(
            shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        self._fused_rmsnorm_entry(x, weight, cluster_axis, num_links)
        ttnn.deallocate(x)

    def _fused_rmsnorm_entry(self, x, weight, cluster_axis, num_links, row_capacity=None):
        # The fused program and its statistics buffers depend on capacity, not the live prefix.
        geometry = (
            (tuple(x.shape), tuple(x.padded_shape))
            if row_capacity is None
            else (row_capacity, x.shape[-1], x.padded_shape[-1])
        )
        key = (
            geometry,
            x.dtype,
            tuple(weight.shape),
            weight.dtype,
            cluster_axis,
            num_links,
        )
        resources = self.fused_rmsnorm_resources.get(key)
        if resources is None:
            pairs = []
            for _ in range(2):
                semaphores = [ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0)]
                stats = ttnn.experimental.dit_fused_distributed_rmsnorm_create_stats_buffer(
                    x, cluster_axis, self.mesh_device, num_links=num_links, weight=weight, row_capacity=row_capacity
                )
                pairs.append((semaphores, stats))
            # All chips must initialize their semaphores before any peer sends.
            ttnn.synchronize_device(self.mesh_device)
            resources = {"pairs": pairs, "next": 0}
            self.fused_rmsnorm_resources[key] = resources
        return resources

    def get_all_to_all_matmul_semaphore(self):
        """ttnn.experimental.all_to_all_matmul's ready_semaphore for this mesh, made on first use (when the first layer
        that runs the op is built) and shared by every layer and both call sites (the early-Q stem and the converse
        wkv_b2): their calls run one after another and each returns it to zero. The op keys its fields by the ring
        position of the chip that sends the ready, so one semaphore serves every call on the TP axis, whatever its
        shape or cores (the Q stem beside the KV stem runs on the attention sub-device's cores).

        Dedicated to all_to_all_matmul: do not hand all_to_all_matmul_semaphore to any other op (indexer_fused has its
        own). It lives on sub_device_crs, which must cover the op's port and fabric_tx cores; the op refuses it
        otherwise. In L1, as the op's per-call-site resources were before it: made at construction it sits at the top
        of L1, clear of the circular buffers of later programs."""
        if self.all_to_all_matmul_semaphore is None:
            self.all_to_all_matmul_semaphore = ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0)
            # Every chip must have zeroed its copy before any neighbour bumps it.
            ttnn.synchronize_device(self.mesh_device)
        return self.all_to_all_matmul_semaphore

    def get_indexer_fused_semaphore(self):
        """ttnn.experimental.indexer_fused's ready_semaphore for this mesh, made on first use (when the first indexer
        layer is built) and shared by every layer: their calls run one after another and each returns it to zero. In
        L1_SMALL when the mesh has one, like the other model-wide semaphores.

        Dedicated to indexer_fused: do not hand indexer_fused_semaphore to any other op. The op relies on it being back
        at zero after every call, and a neighbour's ready may land while this chip still runs an earlier op.
        It lives on sub_device_crs, which must cover the worker grid's row 0 (the op's ports); the op refuses it
        otherwise, so keep that in mind when changing the sub-device layout. One semaphore serves one (sp_axis,
        num_links): every indexer layer of a model uses the same."""
        if self.indexer_fused_semaphore is None:
            l1_small_view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1_SMALL)
            buffer_type = ttnn.BufferType.L1_SMALL if l1_small_view.total_bytes_per_bank > 0 else ttnn.BufferType.L1
            self.indexer_fused_semaphore = ttnn.create_global_semaphore(
                self.mesh_device, self.sub_device_crs, 0, buffer_type
            )
            # Every chip must have zeroed its copy before any neighbour bumps it.
            ttnn.synchronize_device(self.mesh_device)
        return self.indexer_fused_semaphore

    def get_sparse_mla_overlap_resources(self, profile: str) -> SparseMlaOverlapResources:
        """Create or return the sparse-MLA overlap profile: KV gather on the top worker row, top-k on the rest.

        Resource creation happens outside the hot forward path. Semaphore allocation is followed by a
        mesh-wide synchronization so every participating device observes the zero initialization before
        the first Fabric atomic increment. After a release, the next call registers a new manager over the
        same semaphore pair (see sparse_mla_overlap_semaphores).
        """
        profile = profile.lower()
        profile = _SPARSE_MLA_OVERLAP_PROFILE_ALIASES.get(profile, profile)
        if profile == "auto":
            grid = self.mesh_device.compute_with_storage_grid_size()
            profile = {
                (11, 10): "qb2_rows1",
                (12, 10): "loudbox_rows1",
            }.get((grid.x, grid.y))
            if profile is None:
                raise ValueError(
                    "automatic sparse MLA overlap requires an 11x10 QB2 or 12x10 "
                    f"LoudBox/Galaxy Tensix grid, got {grid.x}x{grid.y}"
                )
        if profile not in _SPARSE_MLA_OVERLAP_PROFILE_GRIDS:
            raise ValueError(
                f"unknown sparse MLA overlap profile {profile!r}; expected one of "
                f"{sorted([*_SPARSE_MLA_OVERLAP_PROFILE_GRIDS, *_SPARSE_MLA_OVERLAP_PROFILE_ALIASES])}"
            )
        existing = self.sparse_mla_overlap_resources
        if existing is not None:
            if existing.profile != profile:
                raise ValueError(
                    f"mesh already owns sparse MLA overlap profile {existing.profile!r}; "
                    f"cannot also create {profile!r}"
                )
            return existing

        grid = self.mesh_device.compute_with_storage_grid_size()
        expected_grid = _SPARSE_MLA_OVERLAP_PROFILE_GRIDS[profile]
        if (grid.x, grid.y) != expected_grid:
            raise ValueError(
                f"sparse MLA overlap profile {profile!r} requires a {expected_grid[0]}x{expected_grid[1]} "
                f"Tensix grid, got {grid.x}x{grid.y}"
            )

        topk_core_grid, gather_core_grid = attention_and_communication_grids(grid)

        semaphores = self.sparse_mla_overlap_semaphores.get(profile)
        if semaphores is None:
            l1_small_view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1_SMALL)
            semaphore_buffer_type = (
                ttnn.BufferType.L1_SMALL if l1_small_view.total_bytes_per_bank > 0 else ttnn.BufferType.L1
            )
            semaphores = tuple(
                ttnn.create_global_semaphore(self.mesh_device, gather_core_grid, 0, semaphore_buffer_type)
                for _ in range(2)
            )
            ttnn.synchronize_device(self.mesh_device)
            self.sparse_mla_overlap_semaphores[profile] = semaphores
        # A reused pair is at zero: release resets it after draining.
        ready_semaphore, data_valid_semaphore = semaphores

        manager_id = self.mesh_device.create_sub_device_manager(
            [ttnn.SubDevice([topk_core_grid]), ttnn.SubDevice([gather_core_grid])],
            0,
        )

        resources = SparseMlaOverlapResources(
            profile=profile,
            manager_id=manager_id,
            topk_subdevice_id=ttnn.SubDeviceId(0),
            gather_subdevice_id=ttnn.SubDeviceId(1),
            topk_core_grid=topk_core_grid,
            gather_core_grid=gather_core_grid,
            ready_semaphore=ready_semaphore,
            data_valid_semaphore=data_valid_semaphore,
        )
        self.sparse_mla_overlap_resources = resources
        logger.info(
            f"Sparse MLA overlap profile {profile}: top-k={topk_core_grid.num_cores()} cores, "
            f"KV gather={gather_core_grid.num_cores()} cores"
        )
        return resources

    def reset_sparse_mla_overlap_semaphores(self) -> None:
        """Drain and restore caller-owned gather semaphores after an aborted overlap region."""
        resources = self.sparse_mla_overlap_resources
        if resources is None:
            return
        ttnn.synchronize_device(self.mesh_device)
        ttnn.reset_global_semaphore_value(resources.ready_semaphore, 0)
        ttnn.reset_global_semaphore_value(resources.data_valid_semaphore, 0)
        ttnn.synchronize_device(self.mesh_device)

    def release_sparse_mla_overlap_manager(self) -> None:
        """Idempotently drain, reset the semaphores, and unregister the overlap's sub-device manager before mesh close.

        The semaphore pair stays with this TT_CCL for the next model built on the mesh."""
        resources = self.sparse_mla_overlap_resources
        if resources is None:
            return
        self.mesh_device.clear_loaded_sub_device_manager()
        self.reset_sparse_mla_overlap_semaphores()
        self.mesh_device.remove_sub_device_manager(resources.manager_id)
        self.sparse_mla_overlap_resources = None

    def get_mla_ring_attention_buffers(
        self,
        *,
        seq_len,
        kv_lora_rank,
        qk_rope_head_dim,
        qk_head_dim,
        v_head_dim,
        num_heads,
        tp_axis,
        dtype=ttnn.bfloat8_b,
    ):
        """Lazily allocate (once per mesh) and return the persistent ring-attention buffers shared by
        every layer's MLA: the all-gather K/V output buffers plus the dummy joint_q/kv/v placeholders
        (seq_len=0) that ring_joint_scaled_dot_product_attention requires. All MLA layers share one
        config + seq_len + mesh, so a single set is reused at a stable address across layers -- layers
        run sequentially (no in-flight overlap), and the fixed address also keeps the op's fabric
        reduction order identical for bit-exact determinism. Cached by shape signature so distinct
        configs/seq_lens on the same mesh get their own set. Returns a dict of ttnn.Tensor."""
        import torch

        key = (seq_len, kv_lora_rank, qk_rope_head_dim, qk_head_dim, v_head_dim, num_heads, tp_axis, dtype)
        if key in self.mla_ring_attention_buffers:
            return self.mla_ring_attention_buffers[key]

        mesh_shape = tuple(self.mesh_device.shape)
        num_heads_local = num_heads // self.mesh_device.shape[tp_axis]
        v_shard_dims = [None, None]
        v_shard_dims[tp_axis] = 1  # TP heads
        k_shard_dims = [None, None]  # replicated across the mesh
        joint_shard_dims = [None, None]
        joint_shard_dims[tp_axis] = 1  # shard on head dimension

        def _alloc(tensor, *, shard_dims=None, replicate=False):
            mapper = (
                ttnn.ReplicateTensorToMesh(self.mesh_device)
                if replicate
                else ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=mesh_shape, dims=shard_dims)
            )
            return ttnn.from_torch(
                tensor,
                device=self.mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=mapper,
            )

        assert num_heads_local * self.mesh_device.shape[tp_axis] == num_heads
        buffers = {
            "persistent_k_output_buffer": _alloc(
                torch.zeros(1, 1, seq_len, kv_lora_rank + qk_rope_head_dim), shard_dims=k_shard_dims
            ),
            "persistent_v_output_buffer": _alloc(
                torch.zeros(1, num_heads, seq_len, v_head_dim), shard_dims=v_shard_dims
            ),
            "joint_q": _alloc(torch.zeros(1, num_heads, 0, qk_head_dim), shard_dims=joint_shard_dims),
            "joint_kv": _alloc(torch.zeros(1, 1, 0, kv_lora_rank + qk_rope_head_dim), replicate=True),
            "joint_v": _alloc(torch.zeros(1, num_heads, 0, v_head_dim), shard_dims=joint_shard_dims),
        }
        self.mla_ring_attention_buffers[key] = buffers
        return buffers

    def get_mla_chunked_kv_buffer(self, *, cache_batch, seq_len, kvpe_dim, dtype=ttnn.bfloat8_b):
        """Lazily allocate (once per mesh) and return the combined gathered-KV scratch buffer used by
        the chunked-prefill ring_mla op (persistent_output_buffer_kv). It's scratch -- each layer's
        gather overwrites it, it holds no per-layer state -- and uniform across layers (cache_batch =
        slot_num*layer_num, seq_len, mesh are all fixed for a model), so one buffer is shared by every
        layer's MLA instead of re-allocating a full slot_num*layer_num buffer per layer. Replicated
        across the mesh ([None, None]); cached by shape signature."""
        import torch

        key = (cache_batch, seq_len, kvpe_dim, dtype)
        if key not in self.mla_chunked_kv_buffers:
            self.mla_chunked_kv_buffers[key] = ttnn.from_torch(
                torch.zeros(cache_batch, 1, seq_len, kvpe_dim),
                device=self.mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(
                    self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=[None, None]
                ),
            )
        return self.mla_chunked_kv_buffers[key]

    def _claim_attention_semaphore(self):
        if self._unclaimed_attention_semaphores:
            return self._unclaimed_attention_semaphores.pop(0)
        return ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0)

    def get_ring_attention_semaphores(self):
        """Claim both handles at dense MLA construction, before trace capture."""
        return self.get_layer_shared(
            "ring_attention_semaphores", lambda: [self._claim_attention_semaphore() for _ in range(2)]
        )

    def get_sliding_window_semaphore(self):
        """Only sliding window cache transfers may increment this persistent tree counter."""

        def claim():
            semaphore = self._claim_attention_semaphore()
            # No peer may enter the gather until initialization lands everywhere.
            ttnn.synchronize_device(self.mesh_device)
            return semaphore

        return self.get_layer_shared("glm54_window_semaphore", claim)

    def get_layer_shared(self, key, build):
        """The object ``build()`` made for ``key`` on this mesh, built on first use: state a model variant's layers
        share (they run serially). ``key`` names the owner and every input ``build`` depends on."""
        if key not in self.layer_shared:
            self.layer_shared[key] = build()
        return self.layer_shared[key]

    def get_sparse_kv_dispatch_planner(self, links: int):
        """The sparse KVPE dispatch planner; layers run serially and share it."""
        if self.sparse_kv_dispatch_planner is None:
            # Imported here: the tt.mla package imports this module.
            from models.demos.deepseek_v3_d_p.tt.mla.sparse_kv_dispatch import SparseKvDispatchPlanner

            self.sparse_kv_dispatch_planner = SparseKvDispatchPlanner(self.mesh_device, links)
        if self.sparse_kv_dispatch_planner.links != links:
            raise ValueError(
                "every MLA layer must use one dispatch link count: "
                f"{self.sparse_kv_dispatch_planner.links}, then {links}"
            )
        return self.sparse_kv_dispatch_planner

    @staticmethod
    def sparse_kv_gather_key(*, seq_len, row_width, dtype, layout):
        """The sparse KV gather buffer's key: its cache representation."""
        return (seq_len, row_width, dtype, layout)

    def reserve_mla_sparse_kv_gather_rows(self, *, rows, **spec):
        """Reserve `rows` rows of the sparse KV gather buffer for the cache representation `spec` (seq_len = the cache's
        rows, row_width, dtype, layout). Every layer reserves its worst case at construction and the buffer holds the
        most any of them reserved. A larger reservation after the buffer is allocated makes the next get allocate a
        larger one; the smaller one stays allocated, since a trace captured with it keeps its address."""
        key = self.sparse_kv_gather_key(**spec)
        assert 0 < rows <= key[0], f"a gather buffer of {rows} rows for a cache of {key[0]}"
        if rows <= self.mla_sparse_kv_gather_rows.get(key, 0):
            return
        self.mla_sparse_kv_gather_rows[key] = rows
        buffer = self.mla_sparse_kv_gather_buffers.pop(key, None)
        if buffer is not None:
            self.mla_sparse_kv_gather_outgrown.append(buffer)

    def get_mla_sparse_kv_gather_buffer(self, *, seq_len, row_width, dtype, layout):
        """Return the output scratch for sparse MLA's SP KV-prefix gather, allocated on first use with the rows
        reserved for it (reserve_mla_sparse_kv_gather_rows).

        Each layer gathers one selected cache slot's prefix into this replicated batch-1 scratch (or dispatches
        compact rows into it), overwriting it before sparse SDPA consumes it. Layers run serially, so one
        stable-address buffer per cache representation is sufficient for the model.
        """
        import torch

        key = self.sparse_kv_gather_key(seq_len=seq_len, row_width=row_width, dtype=dtype, layout=layout)
        if key not in self.mla_sparse_kv_gather_buffers:
            rows = self.mla_sparse_kv_gather_rows.get(key)
            assert rows is not None, f"no layer reserved a sparse KV gather buffer for {key}"
            self.mla_sparse_kv_gather_buffers[key] = ttnn.from_torch(
                torch.zeros(1, 1, rows, row_width),
                device=self.mesh_device,
                layout=layout,
                dtype=dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        return self.mla_sparse_kv_gather_buffers[key]

    def get_mla_high_bw_all_gather_buffer(self, *, name, shape, dtype, layout):
        """Return a cached high_bw_all_gather DRAM output (MLA's TP gathers, MTP's gathers), made on first use.

        Layers execute serially, so one buffer for each fixed activation shape can be shared across the
        model.  ``shape`` is the maximum (fixed) prefill chunk shape seen by the corresponding gather.
        """
        key = (name, tuple(shape), dtype, layout)
        if key not in self.mla_high_bw_all_gather_buffers:
            self.mla_high_bw_all_gather_buffers[key] = ttnn.empty(
                shape,
                dtype=dtype,
                layout=layout,
                device=self.mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return self.mla_high_bw_all_gather_buffers[key]

    def high_bw_all_gather_borrowed(self, t, *, name, dim, cluster_axis):
        """``t`` gathered along ``dim`` over ``cluster_axis``, in mesh order.

        high_bw_all_gather into a persistent DRAM buffer (one per ``name`` and shape) with MLA's shared counters, so
        a gather adds no L1_SMALL of its own. The result is borrowed: it holds until the next gather into the same
        buffer; callers consume it and do not deallocate it (nor a view of it).
        """
        shape = list(t.shape)
        shape[dim] *= self.mesh_device.shape[cluster_axis]
        output = self.get_mla_high_bw_all_gather_buffer(name=name, shape=shape, dtype=t.dtype, layout=t.layout)
        ready_semaphore, data_valid_semaphore = self.get_mla_high_bw_gather_semaphores()
        return ttnn.experimental.high_bw_all_gather(
            t,
            dim=dim,
            output_tensor=output,
            cluster_axis=cluster_axis,
            ready_semaphore=ready_semaphore,
            data_valid_semaphore=data_valid_semaphore,
        )

    def get_mla_high_bw_gather_semaphores(self):
        """ready and data_valid counters shared by the model's serial high_bw_all_gather calls (MLA, MTP).

        Without them each gather program allocates its own pair on its first (cache-miss) call, mid-forward, under
        whatever L1 activation is live at that moment; that pair outlives the activation and can land inside a later
        op's static CB range. Call this at model construction so the pair sits at the top of an empty L1 heap.
        """
        if self.mla_high_bw_gather_semaphores is None:
            l1_small_view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1_SMALL)
            buffer_type = ttnn.BufferType.L1_SMALL if l1_small_view.total_bytes_per_bank > 0 else ttnn.BufferType.L1
            self.mla_high_bw_gather_semaphores = tuple(
                ttnn.create_global_semaphore(self.mesh_device, self.sub_device_crs, 0, buffer_type) for _ in range(2)
            )
            # Every chip must have zeroed its copies before any neighbour bumps them.
            ttnn.synchronize_device(self.mesh_device)
        return self.mla_high_bw_gather_semaphores

    def get_indexer_ring_k_buffer(self, *, local_k, sp_axis):
        """Return the persistent full-K output buffer for the fused ring indexer.

        ``local_k`` is the persistent local cache [B,1,T/ring,D]. In indexed mode the fused op gathers
        only the selected slot over ``sp_axis`` -- or over the complete mesh when ``sp_axis`` is None --
        into [1,1,T,D] while scoring arriving bands. All layers execute serially and share the same
        index-cache geometry, so one stable-address scratch buffer per shape/dtype is sufficient for
        the whole model instead of allocating a full gathered cache per layer.
        """
        import torch

        local_shape = tuple(local_k.shape)
        # sp_axis None means the gather spans the complete mesh, so the ring is every device.
        ring_size = self.mesh_device.get_num_devices() if sp_axis is None else self.mesh_device.shape[sp_axis]
        global_seq_len = local_shape[2] * ring_size
        key = (global_seq_len, local_shape[3], local_k.dtype, sp_axis)
        if key not in self.indexer_ring_k_buffers:
            self.indexer_ring_k_buffers[key] = ttnn.from_torch(
                torch.zeros(1, 1, global_seq_len, local_shape[3]),
                device=self.mesh_device,
                layout=ttnn.TILE_LAYOUT,
                dtype=local_k.dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        return self.indexer_ring_k_buffers[key]

    def get_shared_rs_intermediate(self, input_tensor, topology, cluster_axis=None):
        """Lazily allocate (once per mesh and input shape) and return the shared reduce_scatter intermediate
        accumulator. The Ring tiled path requires the persistent intermediate to have the same
        shape, dtype, and layout as its input. The Linear path retains its double-sized leading
        dimension for forward/backward halves. Interleaved DRAM, replicated across the mesh. A
        single buffer is reused at a stable address by every shared-expert reduce_scatter of one shape — all
        layers of a model share the same shape and run sequentially, so one buffer per shape is safe. Keyed by
        shape because models of different sequence lengths can share a mesh (a packed model, whose shared expert
        sees forward_chunks chunks' rows, and a one-chunk model built after it on the same device)."""
        import torch

        intermediate_shape = list(input_tensor.shape)
        # The op runs Ring as Linear on an axis that is not wired to wrap, so size for what it will use.
        if ttnn.get_usable_topology(input_tensor, topology, cluster_axis) == ttnn.Topology.Linear:
            intermediate_shape = [2] + intermediate_shape
        key = (tuple(intermediate_shape), input_tensor.dtype, input_tensor.layout)
        if key not in self.shared_rs_intermediates:
            self.shared_rs_intermediates[key] = ttnn.from_torch(
                torch.zeros(intermediate_shape),
                device=self.mesh_device,
                layout=input_tensor.layout,
                dtype=input_tensor.dtype,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
            )
        return self.shared_rs_intermediates[key]

    def set_shared_rs_input_keepalive(self, input_tensor):
        """Hold the shared-expert reduce_scatter INPUT alive until the next shared-expert forward,
        so the concurrent (overlapped) dispatch cannot reuse its DRAM slot mid-flight. A single slot
        shared across all sequentially-run layers: each layer's forward overwrites it, releasing the
        previous layer's input (its refcount drops to zero and the DRAM is freed). This must live on
        tt_ccl (one instance for the whole model), NOT on the per-layer TtSharedExpert object — the
        latter would pin one RS input per layer for the model's lifetime, leaking DRAM every layer."""
        self.shared_rs_input_keepalive = input_tensor

    def get_and_cycle_barrier_semaphore_handle(self, cluster_axis=None):
        semaphore_index = 2 if cluster_axis is None else cluster_axis
        current_idx = self.barrier_semaphore_idx[semaphore_index]
        self.barrier_semaphore_idx[semaphore_index] = (current_idx + 1) % 2
        return self.barrier_semaphore_handles[semaphore_index][current_idx]

    def get_and_cycle_ag_semaphore_handles(self, cluster_axis=None):
        semaphore_index = 2 if cluster_axis is None else cluster_axis
        current_idx = self.ag_semaphores_idx[semaphore_index]
        self.ag_semaphores_idx[semaphore_index] = (current_idx + 1) % 2
        return self.ag_semaphore_handles[semaphore_index][current_idx]

    def get_and_cycle_rs_semaphore_handles(self, cluster_axis=None):
        semaphore_index = 2 if cluster_axis is None else cluster_axis
        current_idx = self.rs_semaphores_idx[semaphore_index]
        self.rs_semaphores_idx[semaphore_index] = (current_idx + 1) % 2
        return self.rs_semaphore_handles[semaphore_index][current_idx]

    def get_num_links(self, cluster_axis=None):
        """Get the number of available Ethernet links for CCL operations on this mesh device."""
        return get_num_links(self.mesh_device, cluster_axis)


# =============================================================================
# Topology auto-detection
# =============================================================================


# Tiles of output a Wormhole core computes at once in matmul_reduce_scatter's matmul. The automatic program's L1 estimate
# falls short above it (GLM-5.3 at TP=8, 2048 rows: 8 x 24 tiles a core).
_MM_RS_MAX_OUT_BLOCK_TILES = 128


def _mm_rs_program_config(x: ttnn.Tensor, weight: ttnn.Tensor, grid: ttnn.CoreCoord):
    """The automatic 2D program with fewer rows a block, or None where the automatic one fits."""
    m, k, n = (d // ttnn.TILE_SIZE for d in (x.padded_shape[-2], x.padded_shape[-1], weight.padded_shape[-1]))
    per_core_m, per_core_n = -(-m // grid.y), -(-n // grid.x)
    if per_core_m * per_core_n <= _MM_RS_MAX_OUT_BLOCK_TILES:
        return None
    rows = [h for h in range(1, per_core_m + 1) if per_core_m % h == 0]
    out_block_h = max([h for h in rows if h * per_core_n <= _MM_RS_MAX_OUT_BLOCK_TILES], default=1)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=max(w for w in range(1, 5) if k % w == 0),
        out_subblock_h=1,
        out_subblock_w=max(w for w in range(1, 5) if per_core_n % w == 0),  # fp32 dest: 4 tiles
        out_block_h=out_block_h,
        out_block_w=per_core_n,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
    )


def matmul_reduce_scatter(
    tt_ccl: "TT_CCL",
    x: ttnn.Tensor,
    weight: ttnn.Tensor,
    *,
    cluster_axis: int,
    scatter_dim: int,
    topology: ttnn.Topology,
    num_links: int,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
    use_column_major_ccl: bool = False,
    math_fidelity: ttnn.MathFidelity = ttnn.MathFidelity.HiFi2,
) -> ttnn.Tensor:
    """x @ weight, then a reduce-scatter of the partial products over `cluster_axis`. One fused op on Blackhole; that op
    hangs on Wormhole, so there it is a matmul and a reduce-scatter, at `math_fidelity`."""
    if x.device().arch() == ttnn.Arch.BLACKHOLE:
        return ttnn.experimental.matmul_reduce_scatter_prefill(
            x,
            weight,
            cluster_axis=cluster_axis,
            scatter_dim=scatter_dim,
            topology=topology,
            num_links=num_links,
            memory_config=memory_config,
            use_column_major_ccl=use_column_major_ccl,
        )
    grid = x.device().compute_with_storage_grid_size()
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        x.device().arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    program_config = _mm_rs_program_config(x, weight, grid)
    partial = ttnn.linear(
        x,
        weight,
        dtype=ttnn.bfloat16,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        compute_kernel_config=compute_kernel_config,
        program_config=program_config,
        core_grid=ttnn.CoreGrid(y=grid.y, x=grid.x) if program_config is None else None,
    )
    out = ttnn.experimental.reduce_scatter_minimal_async(
        partial,
        persistent_output_buffers=None,
        dim=scatter_dim % len(partial.shape),
        multi_device_global_semaphore=tt_ccl.get_and_cycle_rs_semaphore_handles(cluster_axis=cluster_axis),
        barrier_semaphore=tt_ccl.get_and_cycle_barrier_semaphore_handle(cluster_axis=cluster_axis),
        num_links=num_links,
        memory_config=memory_config,
        topology=topology,
        cluster_axis=cluster_axis,
        compute_kernel_config=compute_kernel_config,
    )
    ttnn.deallocate(partial)
    return out


def matmul_reduce_scatter_split(
    tt_ccl: "TT_CCL",
    x: ttnn.Tensor,
    weight: ttnn.Tensor,
    split_width: int,
    *,
    cluster_axis: int,
    scatter_dim: int,
    topology: ttnn.Topology,
    num_links: int,
    compute_kernel_config: ttnn.ComputeConfigDescriptor,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
    split_memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """matmul_reduce_scatter with each chip's output split by columns: [0, split_width) in `memory_config`, the rest in
    `split_memory_config`. The fused op writes them apart; on Wormhole they are sliced from the reduce-scatter's output."""
    if x.device().arch() == ttnn.Arch.BLACKHOLE:
        first, rest = ttnn.experimental.matmul_reduce_scatter_prefill_split(
            x,
            weight,
            split_width,
            cluster_axis=cluster_axis,
            scatter_dim=scatter_dim,
            topology=topology,
            num_links=num_links,
            compute_kernel_config=compute_kernel_config,
            memory_config=memory_config,
            split_memory_config=split_memory_config,
        )
        return first, rest
    out = matmul_reduce_scatter(
        tt_ccl,
        x,
        weight,
        cluster_axis=cluster_axis,
        scatter_dim=scatter_dim,
        topology=topology,
        num_links=num_links,
        math_fidelity=compute_kernel_config.math_fidelity,
    )
    *outer, rows, width = out.shape
    zeros = [0] * len(outer)
    first = ttnn.slice(out, [*zeros, 0, 0], [*outer, rows, split_width], memory_config=memory_config)
    rest = ttnn.slice(out, [*zeros, 0, split_width], [*outer, rows, width], memory_config=split_memory_config)
    ttnn.deallocate(out)
    return first, rest


# todo)) work with the CCL team to find opportunity to simplify this --> e.g., build into TTNN APIs?
def default_topology(mesh_device: ttnn.MeshDevice) -> Optional[ttnn.Topology]:
    """Auto-detect CCL topology based on cluster type and device count."""
    num_devices = mesh_device.get_num_devices()
    if num_devices == 8 and ttnn.cluster.get_cluster_type() in [
        ttnn.cluster.ClusterType.T3K,
        ttnn.cluster.ClusterType.GALAXY,
    ]:
        # NOTE: we always want to do ring if it is available
        return ttnn.Topology.Ring
    elif num_devices > 1:
        # NOTE: this should be a fallback when the ring is not available
        return ttnn.Topology.Linear
    return None


# Per-axis CCL topology, indexed by mesh axis: dim 0 = rows = "Y", dim 1 = cols = "X". SP and TP can sit on
# either axis, so callers pick their entry with [sp_axis] / [tp_axis] (see resolve_per_axis_topology).
# A torus fabric physically wraps a given axis; Ring is only valid on a wrapped axis (otherwise the
# collective hangs forever on a wrap link the fabric does not service — get_usable_topology() keeps
# Ring because the coords span the axis). Reading the *active* fabric config keeps the returned
# topology consistent with whatever was opened, so a (descriptor, fabric, topology) mismatch can't
# silently ask Ring on an unwrapped axis.
_FABRIC_PER_AXIS_TOPOLOGY = {
    # fabric_config: (dim 0 / Y topology, dim 1 / X topology)
    ttnn.FabricConfig.FABRIC_2D_TORUS_X: (ttnn.Topology.Linear, ttnn.Topology.Ring),
    ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (ttnn.Topology.Ring, ttnn.Topology.Linear),
    ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (ttnn.Topology.Ring, ttnn.Topology.Ring),
    ttnn.FabricConfig.FABRIC_1D_RING: (ttnn.Topology.Ring, ttnn.Topology.Linear),
}


def per_axis_topology(
    fabric_config: Optional[ttnn.FabricConfig] = None,
    *,
    mesh_device: Optional[ttnn.MeshDevice] = None,
) -> tuple[ttnn.Topology, ttnn.Topology]:
    """Return the per-axis CCL topology ``(dim0_topology, dim1_topology)`` for the fabric.

    Entry ``i`` drives cluster_axis=i collectives (0 = rows / Y, 1 = cols / X), so the SP and TP
    topologies are ``result[sp_axis]`` and ``result[tp_axis]``. Ring is returned only for an axis the
    fabric physically wraps; every other axis is Linear. When ``fabric_config`` is None the fabric
    opened for ``mesh_device`` is queried so the result always matches it; one of the two must be given.
    """
    if fabric_config is None:
        if mesh_device is None:
            raise ValueError("per_axis_topology needs fabric_config or mesh_device")
        fabric_config = ttnn.get_fabric_config(mesh_device)
    mapped = _FABRIC_PER_AXIS_TOPOLOGY.get(fabric_config)
    if mapped is not None:
        return mapped
    # Unknown fabric → all-Linear. If the fabric name looks ring/torus-capable, this means a wrap-
    # capable fabric was opened but has no per-axis mapping here: collectives would silently run
    # all-Linear (correct but no ring speedup, and a likely sign the mapping needs updating). Warn
    # loudly rather than degrade silently.
    name = getattr(fabric_config, "name", str(fabric_config))
    if "TORUS" in name.upper() or "RING" in name.upper():
        logger.warning(
            f"per_axis_topology: fabric {name} is ring/torus-capable but has no entry in "
            "_FABRIC_PER_AXIS_TOPOLOGY; defaulting to (Linear, Linear) so no axis will ring. "
            "Add it to the mapping if a ring topology is intended."
        )
    return (ttnn.Topology.Linear, ttnn.Topology.Linear)


def resolve_per_axis_topology(topology, sp_axis: int, tp_axis: int):
    """Split a caller-supplied ``topology`` argument into ``(sp_topology, tp_topology)``.

    The companion to ``per_axis_topology`` above: that one derives both axes from a fabric config, this
    one normalizes whatever a caller passed down. Ring is valid only on an axis the fabric physically
    wraps, so the two axes can legitimately differ -- under ``FABRIC_2D_TORUS_X`` the TP axis rings and
    the SP axis has no wrap. Handing one axis's topology to a collective on the other makes it wait
    forever on a wrap link the fabric does not service, so a ``(dim0, dim1)`` tuple is unpacked per axis.
    A scalar applies to both, which preserves non-torus and 1D-ring behavior.

    Shared by ttMLA and the V4 attention blocks and compressors, which all take the same ``topology``
    argument and all own collectives on both axes.
    """
    if isinstance(topology, tuple):
        if len(topology) != 2:
            raise ValueError(f"a per-axis topology tuple must be (dim0, dim1), got {topology}")
        if {sp_axis, tp_axis} != {0, 1}:
            raise ValueError(f"sp_axis and tp_axis must be 0 and 1 in some order, got {sp_axis=}, {tp_axis=}")
        return topology[sp_axis], topology[tp_axis]
    return topology, topology


# =============================================================================
# Device name / link count helpers (copied from TTTv1 ccl.py + model_config.py
# to avoid importing from tt_transformers)
# =============================================================================


def _determine_device_name(mesh_device: ttnn.MeshDevice) -> str:
    """Determine device name based on number of devices and architecture."""
    num_devices = mesh_device.get_num_devices() if mesh_device else 0
    arch_name = ttnn.get_arch_name()
    dram_grid_size = mesh_device.dram_grid_size() if mesh_device else None

    if num_devices == 0:
        return "CPU"

    if "blackhole" in arch_name:
        dict_device_names = {
            1: "P100" if dram_grid_size and dram_grid_size.x == 7 else "P150",
            2: "P300",
            4: "P150x4",
            8: "P150x8",
            # Only a Galaxy carved into 4x4 stages has 16 Blackhole chips in one mesh.
            16: "BHGLX_4x4",
            32: "BHGLX",
        }
    elif "wormhole_b0" in arch_name:
        dict_device_names = {
            1: "N150",
            2: "N300",
            4: "N150x4",
            8: "T3K",
            32: "TG",
        }
    else:
        raise ValueError(f"Unsupported architecture: {arch_name}")

    if num_devices in dict_device_names:
        return dict_device_names[num_devices]
    raise ValueError(f"Unsupported number of devices: {num_devices} for {arch_name}")


def get_num_links(mesh_device: ttnn.MeshDevice, cluster_axis: int | None = None) -> int:
    """
    Get the number of available Ethernet links for CCL operations.

    Args:
        mesh_device: The mesh device to query.
        cluster_axis: Optional cluster axis to query links for.
            - 0: vertical axis (North-South).
            - 1: horizontal axis (East-West).
            - None: minimum across all axes.

    Returns:
        int: The number of available links.
    """
    device_name = _determine_device_name(mesh_device)
    link_dict = {
        "P100": (0, 0),
        "P150": (0, 0),
        "N150": (0, 0),
        "N300": (1, 1),
        "T3K": (1, 1),
        "P150x4": (2, 2),
        "P150x8": (2, 2),
        "P300": (2, 2),
        "BHGLX": (2, 2),  # NOTE: Possible increase to 4 when it's enabled
        "BHGLX_4x4": (2, 2),  # a stage keeps the Galaxy's links on both axes
        "TG": (4, 4),
        "N150x4": (1, 1),
    }
    device_links = link_dict[device_name]
    if cluster_axis is None:
        return min(device_links)
    if cluster_axis in (0, 1):
        # The table is what the box is cabled for; a carved stage or a degraded cable can leave
        # an axis fewer live links, and asking a collective for one more than a hop has fails it.
        live = _live_links_on_axis(mesh_device, cluster_axis)
        return device_links[cluster_axis] if live is None else min(device_links[cluster_axis], live)
    return min(device_links)


def _fabric_wraps_axis(fabric_config, cluster_axis: int) -> bool:
    """Whether `fabric_config` closes mesh axis `cluster_axis` into a ring (axis 0 is Y, axis 1 is X)."""
    wrapped = {
        ttnn.FabricConfig.FABRIC_2D_TORUS_X: (1,),
        ttnn.FabricConfig.FABRIC_2D_TORUS_Y: (0,),
        ttnn.FabricConfig.FABRIC_2D_TORUS_XY: (0, 1),
    }
    return cluster_axis in wrapped.get(fabric_config, ())


def _live_links_on_axis(mesh_device: ttnn.MeshDevice, cluster_axis: int) -> int | None:
    """The fewest fabric links any hop along `cluster_axis` forwards on, or None where the
    fabric is not up to ask. On an axis the fabric wraps, the last-to-first hop counts when
    the two chips are physical neighbours (a submesh of a longer ring has no such hop). A hop
    with no live link counts as 0."""
    shape = tuple(mesh_device.shape)
    if len(shape) != 2 or shape[cluster_axis] < 2:
        return None
    wrapped = shape[cluster_axis] > 2 and _fabric_wraps_axis(ttnn.get_fabric_config(mesh_device), cluster_axis)
    try:
        fewest = None
        for row in range(shape[0]):
            for col in range(shape[1]):
                src = [row, col]
                dst = list(src)
                dst[cluster_axis] += 1
                if dst[cluster_axis] == shape[cluster_axis]:
                    if not wrapped:
                        continue
                    dst[cluster_axis] = 0
                    # Across a physical wrap the first hop keeps the direction of the line's own forward hop.
                    after_dst = list(dst)
                    after_dst[cluster_axis] = 1
                    src_node, dst_node, after_node = (
                        mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(coord)) for coord in (src, dst, after_dst)
                    )
                    wrap_direction = ttnn.get_eth_forwarding_direction(mesh_device, src_node, dst_node)
                    if wrap_direction is None or wrap_direction != ttnn.get_eth_forwarding_direction(
                        mesh_device, dst_node, after_node
                    ):
                        continue
                src_node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(src))
                dst_node = mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(dst))
                count = len(ttnn.get_forwarding_link_indices(mesh_device, src_node, dst_node))
                fewest = count if fewest is None else min(fewest, count)
        return fewest
    except RuntimeError:
        return None

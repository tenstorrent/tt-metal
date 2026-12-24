# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Device-selected slot history and pair selection shared by adjacent Flash blocks."""

import ttnn
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController

from .bfp4 import rounded_index_rows
from .compression import HistoryProjection
from .index_query import TtV41IndexQuery
from .ring_score import TWO_LEVEL_FROM_KEYS, RingScore
from .slot_storage import KV_ROW_BYTES, SLAB_ROWS, STRIPE_ROWS, history_shard, history_stride, uint32_buffer


def gather_projection(src, rows, width):
    """Gather one current projection in token order. Chip columns vary fastest."""
    if tuple(src.shape) != (1, 1, rows, width):
        raise ValueError("Expected the local history projection for this source")
    # Remove tile padding before gathering the pair owners' 80 logical rows.
    row = ttnn.all_gather(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT), dim=2, cluster_axis=1)
    return ttnn.all_gather(row, dim=2, cluster_axis=0)


class HistoryScratch:
    """One serial stage owns these buffers from the owner through its final attention reader."""

    def __init__(self, storage, *, dispatch_from=None, num_links=2):
        mesh = storage.mesh
        self.mesh = mesh
        self.num_links = num_links
        self.overlap = None
        self.controller = None
        self.capacity = storage.max_seq_len // 2
        self.stride = history_stride(self.capacity)
        self.prefix = uint32_buffer(mesh, 1, 1, 1, 1)
        self.rank_length = uint32_buffer(mesh, 1, 1, 1, 1)
        self.kv_shard = history_shard(mesh, 1, self.stride, KV_ROW_BYTES, ttnn.uint8)
        self.key_shard = history_shard(mesh, 1, self.stride, 128, ttnn.bfloat16)
        width = self.stride * 32
        self.dispatching = dispatch_from == 0
        self.kv_gather = (
            None
            if self.dispatching
            else ttnn.zeros((1, 1, width, KV_ROW_BYTES), dtype=ttnn.uint8, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT)
        )
        if dispatch_from is not None:
            if not ttnn.experimental.is_sparse_kv_dispatch_supported(mesh, STRIPE_ROWS, width, num_links):
                raise ValueError(f"Unsupported Flash KV dispatch geometry: {width} pairs, {num_links} links")
            self.planner = get_tt_ccl(mesh).get_sparse_kv_dispatch_planner(num_links)
            self.absolute = uint32_buffer(mesh, 1, 1, 160, 512)
            # One owner runs at a time. Even entirely disjoint selections
            # cannot need more than 512 history rows per local query.
            self.compact = self.planner.compact_buffer(
                0, self.kv_shard, distinct_rows=160 * 512, max_rows=width, stripe_chunk=STRIPE_ROWS
            )
        # topk_large_indices selects 2048 blocks of 32 pairs. Its maxima pass
        # supports at most 2M keys. Unsupported widths keep the single-level path.
        self.block_max = None
        if TWO_LEVEL_FROM_KEYS <= width <= 2097152:
            self.block_max = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 160, width // 32]),
                ttnn.bfloat16,
                ttnn.ROW_MAJOR_LAYOUT,
                mesh,
                ttnn.DRAM_MEMORY_CONFIG,
            )

    def enable_overlap(self, profile):
        self.ccl = get_tt_ccl(self.mesh)
        self.overlap = self.ccl.get_sparse_mla_overlap_resources(profile)
        self.controller = SubDeviceTraceController(self.mesh)

    def release_overlap(self):
        # Called only after releasing all traces under their original managers.
        if self.overlap is not None:
            self.ccl.release_sparse_mla_overlap_manager()
            self.overlap = self.controller = None

    def gather(self, **options):
        # The kernel writes max(committed pairs - one slab, 0) on every replay.
        # The collective adds one slab, rounding up within each chip's fixed stride.
        ttnn.experimental.high_bw_all_gather(
            self.kv_shard,
            dim=2,
            output_tensor=self.kv_gather,
            num_links=self.num_links,
            cluster_axis=None,
            full_mesh_outer_axis=0,
            gathered_prefix_tensor=self.prefix,
            gathered_slab_global=SLAB_ROWS,
            **options,
        )

    def dispatch(self, metadata, scores, ranked, selected, slots, *, native_ties=False):
        # The window is local and independent of the 512 history winners.
        ttnn.experimental.deepseek_prefill.compose_flash_indices(
            metadata, scores, ranked, self.absolute, slots, native_ties=native_ties
        )
        # Each owner rewrites the same selection buffer. Never reuse the
        # preceding selection's routes, even within the same packed forward.
        self.planner.invalidate()
        plan = self.planner.plan(self.absolute, stripe_chunk=STRIPE_ROWS, max_rows=self.stride * 32)
        # Keep the plan local through dispatch and window attachment. Its
        # temporary tables must not survive into an earlier trace's replay.
        self.planner.invalidate()
        # The active shard already contains this record's slot. ALL needs no
        # prefix/rest split, so there is no chunk start to freeze at capture.
        self.planner.dispatch(
            self.kv_shard, self.compact, plan, ttnn.experimental.SparseKvDispatchPart.ALL, query_rows=160, sp_axis=0
        )
        ttnn.experimental.deepseek_prefill.attach_flash_window(metadata, plan.compact_indices, selected, slots)

    def rank_and_gather(self, scores):
        resources = self.overlap
        if resources is None:
            ranked = rank_pairs(scores, self.rank_length, block_max=self.block_max)
            self.gather()
            return ranked

        # GLM's closed overlap region. NoC0 reads scores while the fabric
        # routers write KV on NoC1. Clearing the manager joins both branches.
        try:
            self.controller.sub_device_load(resources.manager_id)
            try:
                ranked = rank_pairs(
                    scores,
                    self.rank_length,
                    block_max=self.block_max,
                    subdevice_id=resources.topk_subdevice_id,
                    sub_core_grids=resources.topk_core_grid,
                    dram_read_noc=ttnn.NOC.NOC_0,
                )
                self.gather(
                    subdevice_id=resources.gather_subdevice_id,
                    sub_core_grids=resources.gather_core_grid,
                    ready_semaphore=resources.ready_semaphore,
                    data_valid_semaphore=resources.data_valid_semaphore,
                )
            finally:
                self.controller.sub_device_clear()
        except BaseException:
            self.controller.abort_capture()
            self.ccl.reset_sparse_mla_overlap_semaphores()
            raise
        return ranked


class History:
    """Private slot shards are persistent. Active projections are borrowed until the next pair owner."""

    def __init__(self, storage, layer, scratch):
        self.slots = storage.slots
        self.capacity = scratch.capacity
        self.stride = scratch.stride
        self.kv, self.keys = storage.history(layer)
        self.scratch = scratch
        self.active_keys = scratch.key_shard

    @property
    def active_kv(self):
        return self.scratch.compact if self.scratch.dispatching else self.scratch.kv_gather

    def write(self, kv, keys, metadata):
        # A 32-token resume shifts the first pair by 16 rows. Gather just the
        # incoming projections before routing by absolute pair ID on device.
        def stage(gathered, dst, shard, bound, *, rank_bound=False):
            ttnn.experimental.deepseek_prefill.stage_flash_history(
                metadata, gathered, dst, shard, bound, self.capacity, rank_bound=rank_bound
            )

        # Publish the original rounded BF16 projection. Pack just these new
        # rows for the private shards and both attention delivery routes.
        stage(
            ttnn.experimental.deepseek_prefill.pack_flash_bfp4_rows(kv),
            self.kv,
            self.scratch.kv_shard,
            self.scratch.prefix,
        )
        stage(keys, self.keys, self.active_keys, self.scratch.rank_length, rank_bound=True)


def rank_pairs(
    scores,
    rank_length,
    *,
    block_max=None,
    subdevice_id=None,
    sub_core_grids=None,
    dram_read_noc=None,
):
    """Rank causal pairs, optionally beside a KV gather on another subdevice.

    Up to 524288 physical keys, rank 512 blocks and then their 16384 keys.
    Wider contexts use the existing overfetch path.
    """
    return ttnn.experimental.topk_large_indices(
        scores,
        k=512 if scores.shape[-1] <= 524288 else (1024 if block_max is None else 2048),
        valid_length_tensor=rank_length,
        block_max_tensor=block_max,
        two_level_cutover=TWO_LEVEL_FROM_KEYS if block_max is not None else 0,
        subdevice_id=subdevice_id,
        sub_core_grids=sub_core_grids,
        dram_read_noc=dram_read_noc,
    )


class PairSource:
    """Each owner projects its own keys once and publishes 512 positions for its readers."""

    def __init__(self, mesh, checkpoint, role, config, served, scratch):
        if not role.runs_indexer or role.compress_ratio != 2:
            raise ValueError("Expected a Flash ratio-two index source")
        self.projection = HistoryProjection(mesh, checkpoint, role, config)
        prefix = f"layers.{role.layer_id}.attn.indexer."
        a, b = prefix + "wq_b.weight", prefix + "weights_proj.weight"
        weights = checkpoint.load(a, b)
        self.query = TtV41IndexQuery(mesh, wq_b=weights[a], weights_proj=weights[b])
        self.history = History(served.storage, role.layer_id, scratch)
        self.score = RingScore(mesh, num_links=scratch.num_links)
        self.served = served
        self.layer = role.layer_id
        self.selected = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 160, 640]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )

    def update(self, norm, latent, rope, metadata, angles, positions):
        kv, keys = self.projection(norm, angles, positions)
        current = gather_projection(kv, 80, 512)
        e4m3, scale = self.served.history(self.layer, metadata, current, gather_projection(keys, 80, 128))
        decoded = ttnn.experimental.deepseek_prefill.per_token_cast_back(e4m3, scale, output_dtype=ttnn.float32)
        keys = rounded_index_rows(ttnn.to_layout(decoded, ttnn.TILE_LAYOUT), magnitude_bits=7)
        self.history.write(current, ttnn.to_layout(keys, ttnn.ROW_MAJOR_LAYOUT), metadata)
        q, weights = self.query(latent, norm, rope)
        scratch = self.history.scratch
        maxima = scratch.block_max
        scores = self.score(q, self.history.active_keys, weights, metadata, block_max=maxima)
        if scratch.dispatching:
            ranked = rank_pairs(scores, scratch.rank_length, block_max=maxima)
            scratch.dispatch(
                metadata, scores, ranked, self.selected, self.history.slots, native_ties=ranked.shape[-1] == 512
            )
        else:
            ranked = scratch.rank_and_gather(scores)
            ttnn.experimental.deepseek_prefill.compose_flash_indices(
                metadata,
                scores,
                ranked,
                self.selected,
                self.history.slots,
                striped=True,
                native_ties=ranked.shape[-1] == 512,
            )

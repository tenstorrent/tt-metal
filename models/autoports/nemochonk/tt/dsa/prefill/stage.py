# SPDX-License-Identifier: Apache-2.0
"""ProjectionPair adapter for the TP4 indexer and sparse MQA."""

import torch

import ttnn

from ...attention import Attention, upload
from ...dense import coords
from ...million_scan import extended_shards
from . import KERNELS, bind


def allocate(mesh, rows, width):
    return ttnn.empty(
        [rows, width],
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def norm_strip(count):
    assert count in (8, 16, 24, 32, 40, 48)
    return tuple((3 + i // 8, 1 + i % 8) for i in range(count))


class DSA:
    weights = Attention.weights
    normalized_cols = (1536, 2112)
    norm_cores = norm_strip(32)
    excluded = ()
    in_width = 2304
    out_k = 32
    sharing = "auto"
    hybrid = False
    hybrid_native = True
    own_queries = False
    compact = False
    canonical = False
    ordered_bits = False
    early_direct = False
    third_direct = False
    tiled_scan = False
    resident_compact = False
    expand_compact = False
    interleave_rows = False
    sfpu_keys = False
    fast_refine = False
    four_head_refine = False
    local_refine = False
    multicast_index = False
    multicast_quarters = False
    align_cutoff = False
    global_cutoff = False
    fifth_cutoff = False
    spaced_cutoff = False
    adaptive_compact = False
    parallel_select = False
    dual_sender = False
    fast_scatter = False
    four_scatter = False
    zero_scatter = False
    four_consume = False
    share_short = False
    local_kv = False
    spare_kv = False
    pipe_kv = False
    quick_local = False
    row_exp = False
    dense_pages = False
    hold_kv = False
    kv_workspace = None
    _carry_kv = False
    local_index = 0
    kv_slots = 0
    fast_tiles = False
    fast_compact = False
    half_index = False
    half_attention = False
    pull_rows = 1
    publish_rows = 1
    exit_workers = 32
    overlap_projections = False
    paired_up = False
    shared_strips = False
    down128 = False
    prefetch_panels = False
    retain_down = False
    stash_up = 0
    tiled_up = False
    join_first = False
    adjacent_schedule = None
    adjacent_choices = ("publish", "stage", "overlap", "split")
    row_max = False
    screen_bands = False
    early_stream = False
    blend_and_screen = False
    fast_cutoff = False
    sample_threshold = 0
    pilot_carry = False
    pilot_tail = 0
    paired_counts = 0
    screen_octets = False
    fast_tail = False
    adaptive_final = False
    multicast_halves = False
    split_loaders = False
    four_slots = False
    consume_multicast = False
    overlap_loader = False
    striped_tail = False
    shared_tiles = False
    share_startup = False
    ring_pairs = 0
    defer_tail = 0
    pair_stream = False
    flow_ring = False
    dual_ring = False
    relay_ring = False
    relay_depth = 1
    relay_workspace = None
    direct_workspace = None
    chain_relay = False
    short_chain = False
    resident_four = False
    resident_early = False
    resident_bins = False
    resident_append = False
    tail_order = False
    peer_signals = False
    twin_score = False
    twin_pack = False
    quick_pull = False
    score_ahead = 0
    short_packet = False
    feed_ahead = False
    split_feed = False
    balance_readers = False
    pack_blend = False
    fold_mask = False
    relay_prefetch = False
    pilot_burst = False
    pilot_pair = False
    relay_pilot = False
    mask_pairs = False
    hit_path = False
    idle_bins = False
    pilot_lanes = False
    pilot_pool = False
    pilot_tiles = False
    band_cutoff = False
    sparse_table = False
    team_refine = False
    rank_window = False
    fused_window = False
    source_order = False
    direct_rank = False
    pair_digits = False
    retained_pairs = False
    window_stream = False
    pilot_bins = False
    balance_tail = False
    relay_skew = False
    handoff_tail = False
    local_pilot = False
    aligned_loaders = False
    isolated_loaders = False
    key_masks = False
    pipeline_ready = False
    multicast_tiles = False
    multicast_after = 0
    detach_at = 0
    screen_rows = False
    paired = False
    burst = False
    lookahead = True
    tagged_index = False
    peer_index = False
    max_scores = False
    preload_scores = False
    full_stripe = False
    direct = False
    dense_groups = True
    block_qk = False
    qk_row = False
    pv_row = False
    split_kv = True
    kv_pairs = False
    split_direct = True
    split_suffix = False
    implicit_first = False
    repeat_exit = False
    split_pair_suffix = False
    split_small_suffix = False
    short_direct = True
    windows384 = True
    long_shards = None
    overlay = None
    split_merge = False
    refine = None

    def __init__(self, mesh, w):
        self.mesh = mesh
        self.cache = None
        self.params = upload(
            mesh,
            torch.stack(
                [
                    w(f"indexer.{key}.{part}").repeat(n)
                    for key, n in (("q_input_norm", 1), ("k_norm", 24))
                    for part in ("weight", "bias")
                ]
            ),
        )
        self.normalized_x = None

    @classmethod
    def from_decode(cls, attention):
        stage = cls.__new__(cls)
        stage.mesh = attention.mesh
        stage.params = attention.params
        stage.cache = attention.cache
        stage.normalized_x = None
        return stage

    def allocate(self, rows):
        self.normalized_x = allocate(self.mesh, rows, 3072)

    def windowed(self, rows, piece):
        # Put any irregular piece first, where shorter scans make its
        # smaller worker count less expensive. Always reuse local row zero.
        if rows % 128 or self.long_shards:
            sizes = [min(512, rows - off) for off in range(0, rows, 512)]
        else:
            count, tail = divmod(rows, 384)
            if tail == 128 and count:
                tail += 384
                count -= 1
            sizes = ([tail] if tail else []) + [384] * count
        offset = 0
        ops = []
        # Only a single contiguous T4096 invocation can carry CB58 across
        # windows. Independent binds (including a trace replay's first
        # T384 program) always initialize it from the current page table.
        if self.kv_workspace is not None:
            assert self.hold_kv and self.windows384 and not self.long_shards
            assert sizes == [256] + [384] * 10 and self.sharing == "auto"
            assert self.local_kv and self.local_index == 4 and self.parallel_select
        for size in sizes:
            self._carry_kv = self.kv_workspace is not None and offset > 256
            try:
                ops.append(piece(offset, size))
            finally:
                self._carry_kv = False
            offset += size

        if len(ops) == 1:
            return ops[0]

        if self.overlap_projections:
            from .adjacent import sequence

            ops = sequence(sizes, ops)

        def run():
            for op in ops:
                op()

        run.overlaps = 3 * len(sizes) - len(ops) if self.overlap_projections else 0
        return run

    def bind(self, projected, mixed, rows, metadata=None, row_offset=0, cold_segments=False):
        assert self.cache is not None
        if cold_segments:
            assert not row_offset
            return bind(
                self.mesh,
                projected,
                mixed,
                *self.cache,
                tokens=rows,
                params=self.params,
                metadata=metadata,
                fabric=True,
                own_queries=True,
                queries=4,
                shards=2,
                dense_groups=True,
                split_kv=True,
                cold_segments=True,
            )
        hybrid = self.hybrid or self.hybrid_native
        canonical = self.canonical or self.hybrid
        options = dict(
            canonical=canonical,
            repeat_exit=self.repeat_exit,
            ordered_bits=self.ordered_bits and canonical,
            early_direct=self.early_direct and canonical,
        )
        context = self.cache[1].shape[-1] * self.cache[-1]
        sharing = self.sharing
        if sharing == "auto":
            # At 128 rows, give each TP-local query two workers. Larger
            # buckets already have enough independent queries per rank.
            sharing = None
            if metadata is not None and context >= 32768 and rows >= 128:
                if rows < 256:
                    sharing = (4, 8) if context <= 65536 and not hybrid else (2, 4)
                elif self.windows384 and rows == 384:
                    sharing = (4, 4)
                elif rows < 512:
                    sharing = (2, 2)
                elif rows < 1024:
                    sharing = (4, 2)
                else:
                    sharing = (4, 1)
            if (
                self.long_shards
                and rows == 512
                and metadata is not None
                and (context >= 262144 or extended_shards(self, context, self.cache[-1], self.cache[2].shape[-1]))
            ):
                # T512 instances still run in sequence for longer prompts.
                # Preserve exact ordering across the short suffix buckets.
                assert self.hybrid and self.long_shards in (4, 6)
                sharing = (8, self.long_shards)
                options.update(
                    split_index=True,
                    third_direct=self.third_direct,
                    tiled_scan=self.tiled_scan,
                    resident_compact=self.resident_compact,
                    expand_compact=self.expand_compact,
                    share_cutoff=True,
                    fine_cutoff=True,
                    trim_merge=True,
                    prefetch_index=True,
                    split_merge=self.split_merge,
                    screen_rows=self.screen_rows,
                    multicast_index=self.multicast_index,
                    multicast_quarters=self.multicast_quarters,
                    align_cutoff=self.align_cutoff,
                    global_cutoff=self.global_cutoff,
                    fifth_cutoff=self.fifth_cutoff,
                    spaced_cutoff=self.spaced_cutoff,
                    adaptive_compact=self.adaptive_compact,
                    row_max=self.row_max,
                    screen_bands=self.screen_bands,
                    early_stream=self.early_stream,
                    blend_and_screen=self.blend_and_screen,
                    fast_cutoff=self.fast_cutoff,
                    sample_threshold=self.sample_threshold,
                    pilot_carry=self.pilot_carry,
                    pilot_tail=self.pilot_tail,
                    paired_counts=self.paired_counts,
                    screen_octets=self.screen_octets,
                    fast_tail=self.fast_tail,
                    adaptive_final=self.adaptive_final,
                    multicast_halves=self.multicast_halves,
                    split_loaders=self.split_loaders,
                    four_slots=self.four_slots,
                    consume_multicast=self.consume_multicast,
                    overlap_loader=self.overlap_loader,
                    striped_tail=self.striped_tail,
                    shared_tiles=self.shared_tiles,
                    share_startup=self.share_startup,
                    ring_pairs=self.ring_pairs,
                    defer_tail=self.defer_tail,
                    pair_stream=self.pair_stream,
                    flow_ring=self.flow_ring,
                    dual_ring=self.dual_ring,
                    relay_ring=self.relay_ring,
                    relay_depth=self.relay_depth,
                    relay_workspace=self.relay_workspace,
                    chain_relay=self.chain_relay,
                    short_chain=self.short_chain,
                    resident_four=self.resident_four,
                    resident_early=self.resident_early,
                    resident_bins=self.resident_bins,
                    resident_append=self.resident_append,
                    tail_order=self.tail_order,
                    peer_signals=self.peer_signals,
                    twin_score=self.twin_score,
                    twin_pack=self.twin_pack,
                    quick_pull=self.quick_pull,
                    score_ahead=self.score_ahead,
                    short_packet=self.short_packet,
                    feed_ahead=self.feed_ahead,
                    split_feed=self.split_feed,
                    balance_readers=self.balance_readers,
                    pack_blend=self.pack_blend,
                    fold_mask=self.fold_mask,
                    relay_prefetch=self.relay_prefetch,
                    pilot_burst=self.pilot_burst,
                    pilot_pair=self.pilot_pair,
                    relay_pilot=self.relay_pilot,
                    mask_pairs=self.mask_pairs,
                    hit_path=self.hit_path,
                    idle_bins=self.idle_bins,
                    pilot_lanes=self.pilot_lanes,
                    pilot_pool=self.pilot_pool,
                    pilot_tiles=self.pilot_tiles,
                    band_cutoff=self.band_cutoff,
                    sparse_table=self.sparse_table,
                    team_refine=self.team_refine,
                    rank_window=self.rank_window,
                    fused_window=self.fused_window,
                    source_order=self.source_order,
                    direct_rank=self.direct_rank,
                    pair_digits=self.pair_digits,
                    retained_pairs=self.retained_pairs,
                    window_stream=self.window_stream,
                    pilot_bins=self.pilot_bins,
                    balance_tail=self.balance_tail,
                    relay_skew=self.relay_skew,
                    handoff_tail=self.handoff_tail,
                    local_pilot=self.local_pilot,
                    aligned_loaders=self.aligned_loaders,
                    isolated_loaders=self.isolated_loaders,
                    key_masks=self.key_masks,
                    pipeline_ready=self.pipeline_ready,
                    multicast_tiles=self.multicast_tiles,
                    multicast_after=self.multicast_after,
                    detach_at=self.detach_at,
                    four_head_refine=self.four_head_refine,
                    local_refine=self.local_refine,
                    ordered_bits=self.ordered_bits or self.local_refine,
                )
        if sharing is not None:
            queries, shards = sharing
            parallel = self.windows384 and rows == 384 and queries == shards == 4
            owned = parallel or ((self.own_queries or hybrid) and rows in (128, 256, 512))
            if parallel and self.share_short:
                options.update(multicast_tiles=self.multicast_tiles)
            direct = (self.direct or hybrid) and owned and (queries, shards) == (4, 2)
            compact = self.compact or (hybrid and context > 32768)
            split_suffix = compact and (
                (self.split_suffix and parallel)
                or (self.split_pair_suffix and direct and rows == 512)
                or (self.split_small_suffix and rows in (128, 256) and owned and queries == 2)
            )
            options.update(
                fabric=True,
                queries=queries,
                shards=shards,
                own_queries=owned,
                dense_groups=self.dense_groups and owned,
                block_qk=self.block_qk and owned,
                qk_row=self.qk_row and owned,
                pv_row=self.pv_row and owned,
                split_kv=self.split_kv and owned,
                kv_pairs=self.kv_pairs and owned and self.cache[2].shape[-1] == 272,
                split_direct=self.split_direct and (direct or parallel),
                split_suffix=split_suffix,
                implicit_first=split_suffix and self.implicit_first,
                parallel_select=self.parallel_select and parallel,
                dual_sender=self.dual_sender and (parallel or (owned and (queries, shards) == (8, 6))),
                fast_scatter=self.fast_scatter and parallel,
                four_scatter=self.four_scatter and parallel,
                zero_scatter=self.zero_scatter and parallel,
                four_consume=self.four_consume and parallel,
                direct_workspace=self.direct_workspace if parallel else None,
                share_short=self.share_short and parallel,
                local_kv=self.local_kv and parallel,
                spare_kv=self.spare_kv and parallel,
                pipe_kv=self.pipe_kv and parallel,
                quick_local=self.quick_local and parallel,
                row_exp=self.row_exp and parallel,
                dense_pages=self.dense_pages and parallel,
                kv_workspace=self.kv_workspace if parallel else None,
                carry_kv=self._carry_kv and parallel,
                local_index=self.local_index if parallel else 0,
                kv_slots=self.kv_slots if parallel else 0,
                sfpu_keys=self.sfpu_keys and parallel,
                interleave_rows=self.interleave_rows and (parallel or (queries, shards) == (8, 6)),
                fast_tiles=self.fast_tiles and parallel,
                fast_compact=self.fast_compact and (queries, shards) == (8, 6) and self.cache[2].shape[-1] == 272,
                half_index=self.half_index and parallel,
                half_attention=self.half_attention and parallel,
                short_direct=parallel or (self.short_direct and owned and queries == 2 and shards in (2, 4)),
                compact=compact,
                paired=self.paired and rows in (128, 256, 384, 512),
                burst=self.burst and owned,
                tagged_index=self.tagged_index
                and owned
                and (options.get("split_index") or (self.split_direct and (direct or parallel))),
                peer_index=self.peer_index
                and owned
                and (options.get("split_index") or (self.split_direct and (direct or parallel))),
                lookahead=self.lookahead
                and owned
                and (options.get("split_index") or (self.split_direct and (direct or parallel))),
                max_scores=self.max_scores and compact,
                preload_scores=self.preload_scores and compact,
                full_stripe=self.full_stripe and not compact,
                direct=direct,
                fast_refine=self.fast_refine and shards > 1,
                refine=self.refine if shards > 1 else False,
            )
        return bind(
            self.mesh,
            projected,
            mixed,
            *self.cache,
            tokens=rows,
            overlay=self.overlay,
            params=self.params,
            metadata=metadata,
            row_offset=row_offset,
            **options,
        )

    def qnorm(self, x, rows, sync, row_offset=0, helpers=None, workers=None):
        assert row_offset >= 0 and row_offset % 8 == 0 and rows + row_offset <= x.shape[-2]
        cores = workers or [ttnn.CoreCoord(*xy) for xy in self.norm_cores]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        n = len(cores)
        if helpers is not None:
            assert len(helpers) == 32 and n in (24, 32) and rows <= 512 and "qnorm" in sync.peers
            sources = coords(self.mesh, helpers)
        else:
            sources = [x.buffer_address() + row_offset // 8 * 6144] * n
        rt, ct = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            extra = sync(c, "qnorm") if sync is not None else []
            rt[c.x][c.y] = [
                i,
                self.params.buffer_address(),
                sources[i],
                self.normalized_x.buffer_address(),
                *(sources if helpers and n == 24 else []),
                *extra,
            ]
            ct[c.x][c.y] = [(rows + n - 1 - i) // n]
        cbs = []
        for i, count in enumerate((1, 3, 3, 3, 1, 3, 3, 1, 3), 24):
            if i == 32 and helpers is not None:
                continue  # The shared boundary already allocated CB52.
            fp = 28 <= i <= 31
            page = 4096 if fp else 2048
            fmt = ttnn.CBFormatDescriptor(
                buffer_index=i, data_format=ttnn.float32 if fp else ttnn.bfloat16, page_size=page
            )
            cbs.append(ttnn.CBDescriptor(total_size=count * page, core_ranges=grid, format_descriptors=[fmt]))
        flags = [("FUSED_SYNC", "1")] if sync is not None else []
        if sync is not None and "qnorm" in sync.peers:
            assert "entry" in sync.peers
            flags.append(("NEMO_GDP_PANELS", "1"))
        shared = [("NEMO_LOCAL_QNORM", "1")] if helpers is not None else []
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "qnorm_read.cpp"),
            core_ranges=grid,
            compile_time_args=[rows, n] + ttnn.TensorAccessorArgs(x).get_compile_time_args(),
            runtime_args=rt,
            defines=flags + shared,
            config=ttnn.ReaderConfigDescriptor(),
        )
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / "qnorm_compute.cpp"),
            core_ranges=grid,
            compile_time_args=[],
            runtime_args=ct,
            defines=shared,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
            ),
        )
        return [reader, compute], cbs, [], [self.params, self.normalized_x]

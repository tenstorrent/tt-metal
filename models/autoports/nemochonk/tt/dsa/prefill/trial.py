# SPDX-License-Identifier: Apache-2.0
"""Apply DSA prefill experiments to a full prompt or exact window check."""

import argparse
import runpy
import sys

from ...gdp.mixer import ProjectionPair
from ...prefill import Prefill
from .. import cache
from .stage import DSA, norm_strip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--qnorm-workers", type=int, choices=range(8, 49, 8))
    projections = p.add_mutually_exclusive_group()
    projections.add_argument("--fast-projections", action="store_true")
    projections.add_argument("--l1-projections", action="store_true")
    projections.add_argument("--l1-qnorm", action="store_true")
    p.add_argument("--long-shards", type=int, choices=(4, 6))
    p.add_argument("--dsa-pull-rows", type=int, choices=(1, 4, 8, 16), default=DSA.pull_rows)
    p.add_argument("--stash-up", type=int, choices=(0, 96, 192, 240), default=DSA.stash_up)
    p.add_argument("--dsa-publish-rows", type=int, choices=(1, 2, 4, 8), default=DSA.publish_rows)
    p.add_argument("--dsa-exit-workers", type=int, choices=(32, 64), default=DSA.exit_workers)
    p.add_argument("--multicast-after", type=int, default=DSA.multicast_after)
    p.add_argument("--kv-slots", type=int, choices=(0, 2, 4), default=DSA.kv_slots)
    p.add_argument("--local-index", type=int, choices=(0, 1, 2, 4, 8), default=DSA.local_index)
    p.add_argument("--detach-at", type=int, default=DSA.detach_at)
    p.add_argument("--score-ahead", type=int, choices=(0, 24, 48, 96), default=DSA.score_ahead)
    p.add_argument("--pilot-tail", type=int, default=DSA.pilot_tail)
    p.add_argument("--sample-blocks", type=int, choices=range(5), default=DSA.sample_threshold)
    p.add_argument("--paired-counts", type=int, choices=range(3), default=DSA.paired_counts)
    p.add_argument("--relay-depth", type=int, choices=(1, 3), default=DSA.relay_depth)
    p.add_argument("--ring-pairs", type=int, choices=(0, 2, 3), default=DSA.ring_pairs)
    p.add_argument("--defer-tail", type=int, choices=(0, 8192, 16384, 20480), default=DSA.defer_tail)
    p.add_argument("--kv-ties-even", action=argparse.BooleanOptionalAction, default=cache.TIES_EVEN)
    p.add_argument("--tiled-index-cache", action=argparse.BooleanOptionalAction, default=cache.TILED_INDEX)
    options = (
        "hybrid",
        "hybrid_native",
        "own_queries",
        "canonical",
        "ordered_bits",
        "early_direct",
        "third_direct",
        "tiled_scan",
        "resident_compact",
        "expand_compact",
        "interleave_rows",
        "sfpu_keys",
        "fast_refine",
        "four_head_refine",
        "local_refine",
        "multicast_index",
        "multicast_quarters",
        "align_cutoff",
        "global_cutoff",
        "fifth_cutoff",
        "spaced_cutoff",
        "adaptive_compact",
        "parallel_select",
        "dual_sender",
        "fast_scatter",
        "four_scatter",
        "zero_scatter",
        "four_consume",
        "share_short",
        "local_kv",
        "spare_kv",
        "pipe_kv",
        "quick_local",
        "row_exp",
        "dense_pages",
        "hold_kv",
        "fast_tiles",
        "fast_compact",
        "half_index",
        "half_attention",
        "paired_up",
        "overlap_projections",
        "shared_strips",
        "down128",
        "prefetch_panels",
        "retain_down",
        "tiled_up",
        "join_first",
        "row_max",
        "screen_bands",
        "early_stream",
        "blend_and_screen",
        "fast_cutoff",
        "pilot_carry",
        "screen_octets",
        "fast_tail",
        "adaptive_final",
        "multicast_halves",
        "split_loaders",
        "four_slots",
        "consume_multicast",
        "overlap_loader",
        "striped_tail",
        "shared_tiles",
        "share_startup",
        "pair_stream",
        "flow_ring",
        "dual_ring",
        "relay_ring",
        "chain_relay",
        "short_chain",
        "resident_four",
        "resident_early",
        "resident_bins",
        "resident_append",
        "tail_order",
        "peer_signals",
        "twin_score",
        "twin_pack",
        "quick_pull",
        "short_packet",
        "feed_ahead",
        "split_feed",
        "balance_readers",
        "pack_blend",
        "fold_mask",
        "relay_prefetch",
        "pilot_burst",
        "pilot_pair",
        "relay_pilot",
        "mask_pairs",
        "hit_path",
        "idle_bins",
        "pilot_lanes",
        "pilot_pool",
        "pilot_tiles",
        "band_cutoff",
        "sparse_table",
        "team_refine",
        "rank_window",
        "fused_window",
        "source_order",
        "direct_rank",
        "pair_digits",
        "retained_pairs",
        "window_stream",
        "pilot_bins",
        "balance_tail",
        "relay_skew",
        "handoff_tail",
        "local_pilot",
        "aligned_loaders",
        "isolated_loaders",
        "key_masks",
        "pipeline_ready",
        "multicast_tiles",
        "screen_rows",
        "paired",
        "burst",
        "lookahead",
        "tagged_index",
        "peer_index",
        "max_scores",
        "preload_scores",
        "full_stripe",
        "compact",
        "direct",
        "dense_groups",
        "block_qk",
        "qk_row",
        "pv_row",
        "split_kv",
        "kv_pairs",
        "split_direct",
        "split_suffix",
        "implicit_first",
        "repeat_exit",
        "split_pair_suffix",
        "split_small_suffix",
        "short_direct",
        "windows384",
        "split_merge",
        "refine",
    )
    for name in options:
        p.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=getattr(DSA, name))
    p.add_argument(
        "check",
        # Keep tests in process. Server-launching checks must start without importing ttnn.
        choices=(
            "tt.audit",
            "tt.bench",
            "tt.check_packed",
            "tt.dsa.prefill.check_pair",
            "tt.dsa.check",
            "tt.dsa.check_fused",
            "tt.dsa.prefill.check",
            "tt.dsa.prefill.check_dynamic",
            "tt.bench_prompt",
            "tt.dsa.prefill.check_windows",
            "tt.dsa.prefill.check_schedule",
            "tt.dsa.prefill.check_bridge",
            "tt.moe.trial",
            "tt.gdp.precision",
            "tt.teacher",
            "serving.accuracy",
        ),
    )
    p.add_argument("arguments", nargs=argparse.REMAINDER)
    a = p.parse_args()
    # Use exactly the optional schedules selected by this diagnostic.
    Prefill.standard_dsa = False
    cache.TIES_EVEN = a.kv_ties_even
    cache.TILED_INDEX = a.tiled_index_cache or a.tiled_scan
    if a.qnorm_workers:
        DSA.norm_cores = norm_strip(a.qnorm_workers)
    DSA.multicast_after = a.multicast_after
    DSA.detach_at = a.detach_at
    DSA.sample_threshold = a.sample_blocks
    DSA.pilot_tail = a.pilot_tail
    DSA.score_ahead = a.score_ahead
    DSA.paired_counts = a.paired_counts
    DSA.ring_pairs = a.ring_pairs
    DSA.relay_depth = a.relay_depth
    DSA.defer_tail = a.defer_tail
    DSA.pull_rows = a.dsa_pull_rows
    DSA.stash_up = a.stash_up
    if a.stash_up and not a.overlap_projections:
        p.error("Adjacent input weight caching requires --overlap-projections")
    if a.join_first and not a.tiled_up:
        p.error("--join-first requires --tiled-up")
    if a.tiled_up and (
        not a.windows384
        or not a.overlap_projections
        or a.long_shards
        or a.stash_up
        or a.paired_up
        or a.shared_strips
        or a.down128
        or a.dsa_publish_rows != 1
        or a.dsa_exit_workers != 32
        or a.dsa_pull_rows > 8
        or a.l1_projections
        or a.fast_projections
    ):
        p.error("--tiled-up needs standard adjacent W1/W2 with rowwise publication")
    DSA.publish_rows = a.dsa_publish_rows
    DSA.exit_workers = a.dsa_exit_workers
    DSA.local_index = a.local_index
    DSA.kv_slots = a.kv_slots
    if a.tail_order and not (
        a.long_shards == 6 and a.rank_window and a.handoff_tail and a.ordered_bits and a.split_merge
    ):
        p.error("--tail-order requires --rank-window --handoff-tail --ordered-bits --split-merge with six shards")
    if a.tail_order and (a.source_order or a.fused_window or a.direct_rank or a.pair_digits):
        p.error("--tail-order needs the ordinary rank window and sort fallback")
    if a.resident_append and not (a.resident_four and a.hit_path and a.long_shards == 6):
        p.error("--resident-append requires --resident-four --hit-path with six shards")
    if a.resident_bins and not (a.resident_four and a.idle_bins and a.long_shards == 6):
        p.error("--resident-bins requires --resident-four --idle-bins with six shards")
    if a.resident_early and not (a.resident_four and a.long_shards == 6):
        p.error("--resident-early requires --resident-four with six shards")
    if a.split_merge and not a.long_shards:
        p.error("--split-merge requires --long-shards")
    if a.long_shards:
        if not a.hybrid:
            p.error("--long-shards requires --hybrid")
        DSA.long_shards = a.long_shards
    if a.l1_qnorm:
        ProjectionPair.dsa_mode = 3
    if a.l1_projections:
        ProjectionPair.dsa_mode = 2
    if a.fast_projections:
        ProjectionPair.dsa_mode = 1
    if (a.hybrid or a.canonical) and "--hybrid-native" not in sys.argv[1:]:
        a.hybrid_native = False
    if a.hybrid_native and (a.hybrid or a.canonical):
        p.error("--hybrid-native preserves radix order and excludes --hybrid and --canonical")
    for name in options:
        setattr(DSA, name, getattr(a, name))
    print(a, flush=True)
    sys.argv = [a.check, *a.arguments]
    runpy.run_module("models.autoports.nemochonk." + a.check, run_name="__main__")


if __name__ == "__main__":
    main()

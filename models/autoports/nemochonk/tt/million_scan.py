# SPDX-License-Identifier: Apache-2.0
"""Configure the six-shard 512-row windows on a BF16 million-token server."""

from .cache_size import BLOCK, ExtendedConversationPool


def extended_shards(stage, context, block, kv_width):
    # Refine must be requested explicitly below the million-token switch.
    # Only the 240K server and its equivalent paged-window test select this path.
    return (
        context == ExtendedConversationPool.length
        and block == BLOCK
        and kv_width == 512
        and stage.long_shards == 6
        and stage.hybrid
        and not stage.hybrid_native
        and stage.refine is True
    )


def extended_rolling(stage, pages, block, kv_width, rows, tail):
    return (
        extended_shards(stage, pages * BLOCK, block, kv_width)
        and rows == 4096
        and tail == 16
        and stage.sparse_table
        and stage.rank_window
        and stage.team_refine
        and stage.relay_skew
    )


# Adjacent schedules combine the projections with the same
# six-shard transport. Each long window remains exactly 512 rows.
EXTRA = {
    "paired": (False, False),
    "pilot": (True, False),
    "paired_adjacent": (False, True),
    "rolling_adjacent": (False, True),
    "ordered_adjacent": (False, True),
    "ordered_rolling_adjacent": (False, True),
    "skew_rolling_adjacent": (False, True),
    "twin_rolling_adjacent": (False, True),
    "buffered_rolling_adjacent": (False, True),
    "fused_twin_adjacent": (False, True),
    "pooled_twin_adjacent": (False, True),
    "resident_twin_adjacent": (False, True),
    "resident_pool_adjacent": (False, True),
    "fused_buffered_adjacent": (False, True),
    "pilot_adjacent": (True, True),
    "team_adjacent": (False, True),
    "sparse_team_adjacent": (False, True),
    "skew_team_adjacent": (False, True),
}

MODES = (*EXTRA, "striped", "bins", "balanced", "ring", "handoff", "flow", "isolated", "peers", "peers_hand")


def peer_packets(destinations, peers):
    """The relay sends a ready word to every reader after the payload fence."""
    assert len(peers) == len(set(peers)) == 16
    targets = set()
    for lo, hi, count in destinations:
        block = {(x << 16) | y for x in range(lo >> 16, (hi >> 16) + 1) for y in range(lo & 65535, (hi & 65535) + 1)}
        assert len(block) == count and targets.isdisjoint(block)
        targets.update(block)
    assert targets == set(peers)
    return [(xy, xy, 1) for xy in peers]


RESIDENT_MODES = ("resident_twin_adjacent", "resident_pool_adjacent")
RESIDENT_OPTIONS = ("early", "bins", "order", "buffer", "append")


def resident_options(value):
    pieces = value.split(",")
    if len(set(pieces)) != len(pieces) or not set(pieces).issubset(RESIDENT_OPTIONS):
        raise ValueError("Choose each resident option at most once from " + ", ".join(RESIDENT_OPTIONS))
    return value


def configure(stage, mode, options=None):
    if mode not in MODES:
        raise ValueError(f"Unknown long-context scan {mode}")
    assert stage.long_shards == 6 and stage.early_stream and stage.multicast_after == 32768
    assert stage.pilot_carry and stage.pilot_tail == 81920 and stage.sample_threshold == 4
    if mode in ("pooled_twin_adjacent", "resident_pool_adjacent"):
        # The sampled prefix tiles share a read queue. The ordered
        # refinement and all 2048 returned indices stay unchanged.
        stage.pilot_pool = stage.pilot_lanes = True
    if options is not None:
        if mode not in RESIDENT_MODES:
            raise ValueError("Resident modifiers require four-group attention")
        # Only the six-shard score kernel uses these options. Preserve
        # the order of all later refinement and rank-selection passes.
        mods = resident_options(options).split(",")
        stage.resident_early = "early" in mods
        stage.resident_bins = "bins" in mods
        stage.resident_append = "append" in mods
        stage.tail_order = "order" in mods
        if "buffer" in mods:
            stage.relay_depth = 3
    if mode in RESIDENT_MODES:
        # Pair four-group scoring with the twin packer.
        stage.resident_four = stage.twin_pack = True
        stage.feed_ahead = stage.idle_bins = stage.hit_path = True
    if mode in ("pooled_twin_adjacent", "resident_twin_adjacent", "resident_pool_adjacent"):
        mode = "fused_twin_adjacent"
    if mode in ("fused_twin_adjacent", "fused_buffered_adjacent"):
        # Seven entries and six TP drains share the eight scans. Short
        # physical buckets use ordinary adjacent projections as before.
        stage.rolling_edges = "both"
        mode = "buffered_rolling_adjacent" if mode == "fused_buffered_adjacent" else "twin_rolling_adjacent"
    if mode == "buffered_rolling_adjacent":
        stage.relay_depth = 3
        stage.idle_bins = True
        mode = "twin_rolling_adjacent"
    if mode == "twin_rolling_adjacent":
        # MATH processes two key pages in a single DST traversal.
        # Keep the same rolling schedule and skewed relay.
        stage.twin_score = stage.short_packet = True
        mode = "skew_rolling_adjacent"
    if mode in ("ordered_adjacent", "ordered_rolling_adjacent"):
        # The paired source-order path requires the team cutoff and
        # ranked window. Leave the full chronological fallback in place.
        stage.source_order = stage.fused_window = True
        mode = "skew_team_adjacent" if mode == "ordered_adjacent" else "skew_rolling_adjacent"
    if mode in ("rolling_adjacent", "skew_rolling_adjacent"):
        # Only full T4096 chunks use the two alternating buffers. Partial
        # buckets retain the ordinary adjacent window schedule.
        stage.rolling_tail = 16
        mode = "paired_adjacent" if mode == "rolling_adjacent" else "skew_team_adjacent"
    if mode in EXTRA:
        pilot, adjacent = EXTRA[mode]
        stage.mask_pairs = True
        stage.relay_pilot = pilot
        if mode in ("team_adjacent", "sparse_team_adjacent", "skew_team_adjacent"):
            stage.team_refine = stage.rank_window = True
            stage.sparse_table = mode != "team_adjacent"
            stage.relay_skew = mode == "skew_team_adjacent"
        if adjacent:
            stage.overlap_projections = True
            stage.pull_rows = 8
        mode = "peers_hand"
    stage.striped_tail = True
    if mode == "striped":
        return
    stage.pilot_bins = True
    if mode == "balanced":
        stage.balance_tail = True
    if mode in ("ring", "handoff", "flow", "isolated", "peers", "peers_hand"):
        # The per-sender ring uses the table scratch that the detached
        # loader owns in the baseline. Select one transport per trace.
        stage.detach_at = 0
        stage.shared_tiles = True
        stage.aligned_loaders = True
        stage.key_masks = True
        stage.local_pilot = True
        stage.ring_pairs = 3
        stage.handoff_tail = mode in ("handoff", "flow", "isolated", "peers_hand")
        if mode in ("flow", "isolated", "peers", "peers_hand"):
            stage.isolated_loaders = mode == "isolated"
            stage.relay_ring = stage.peer_signals = mode in ("peers", "peers_hand")
            stage.flow_ring = stage.pair_stream = stage.window_stream = True

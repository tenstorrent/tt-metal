# SPDX-License-Identifier: Apache-2.0
"""Paged, chunked prefill from projected queries. One sequence per program."""

from pathlib import Path

import ttnn

from ...million_scan import peer_packets
from .. import cache

KERNELS = Path(__file__).resolve().parent


def _destinations(points):
    """Cover exact physical NoC targets without crossing holes in the worker grid."""
    pending = set(points)
    assert len(pending) == len(points) and len(points) in (4, 8, 16)
    packets = []
    while pending:
        # Starting at the lower left, grow the largest complete rectangle.
        x, y = min(pending)
        xmax = x
        while (xmax + 1, y) in pending:
            xmax += 1
        best = set()
        v = y
        while (x, v) in pending:
            while any((u, v) not in pending for u in range(x, xmax + 1)):
                xmax -= 1
            block = {(a, b) for a in range(x, xmax + 1) for b in range(y, v + 1)}
            if len(block) > len(best):
                best = block
            v += 1
        assert best <= pending
        hi, end = max(best)
        packets.append(((x << 16) | y, (hi << 16) | end, len(best)))
        pending.difference_update(best)
    assert sum(n for _, _, n in packets) == len(points)
    # Verify the encoded rectangles independently of the cover builder.
    reached = set()
    for lo, hi, n in packets:
        rectangle = {(x, y) for x in range(lo >> 16, (hi >> 16) + 1) for y in range(lo & 65535, (hi & 65535) + 1)}
        assert len(rectangle) == n and reached.isdisjoint(rectangle)
        reached.update(rectangle)
    assert reached == set(points)
    return packets


record_keys = None


def bind(
    mesh,
    projected,
    out,
    pos,
    table,
    kv,
    ik_cache,
    block_size,
    tokens=None,
    selected=None,
    timing=None,
    params=None,
    worker_limit=110,
    queries=4,
    fabric=False,
    metadata=None,
    row_offset=0,
    shards=1,
    prune=False,
    compact=False,
    max_scores=False,
    preload_scores=False,
    own_queries=False,
    canonical=False,
    ordered_bits=False,
    early_direct=False,
    third_direct=False,
    tiled_scan=False,
    early_stream=False,
    resident_compact=False,
    expand_compact=False,
    interleave_rows=False,
    sfpu_keys=False,
    fast_refine=False,
    four_head_refine=False,
    local_refine=False,
    paired=False,
    burst=False,
    lookahead=False,
    tagged_index=False,
    peer_index=False,
    full_stripe=False,
    direct=False,
    short_direct=False,
    probe=None,
    refine=None,
    split_index=False,
    share_cutoff=False,
    fine_cutoff=False,
    trim_merge=False,
    split_merge=False,
    dense_groups=False,
    cold_segments=False,
    block_qk=False,
    qk_row=False,
    pv_row=False,
    split_kv=False,
    kv_pairs=False,
    split_direct=False,
    split_suffix=False,
    implicit_first=False,
    repeat_exit=False,
    prefetch_index=False,
    scan_profile=False,
    scan_epochs=False,
    multicast_index=False,
    multicast_quarters=False,
    align_cutoff=False,
    global_cutoff=False,
    sample_threshold=False,
    pilot_histogram=0,
    pilot_carry=False,
    pilot_tail=0,
    fast_cutoff=False,
    lane_cutoff=False,
    fifth_cutoff=False,
    spaced_cutoff=False,
    adaptive_compact=False,
    paired_counts=0,
    parallel_select=False,
    dual_sender=False,
    fast_scatter=False,
    four_scatter=False,
    zero_scatter=False,
    four_consume=False,
    share_short=False,
    local_kv=False,
    spare_kv=False,
    pipe_kv=False,
    row_exp=False,
    local_index=0,
    kv_slots=0,
    fast_tiles=False,
    fast_compact=False,
    half_index=False,
    half_attention=False,
    row_max=False,
    screen_bands=False,
    blend_and_screen=False,
    screen_octets=False,
    fast_tail=False,
    adaptive_final=False,
    multicast_halves=False,
    split_loaders=False,
    four_slots=False,
    consume_multicast=False,
    overlap_loader=False,
    striped_tail=False,
    shared_tiles=False,
    share_startup=False,
    ring_pairs=0,
    defer_tail=0,
    pair_stream=False,
    flow_ring=False,
    dual_ring=False,
    relay_ring=False,
    relay_depth=1,
    relay_workspace=None,
    direct_workspace=None,
    peer_signals=False,
    twin_score=False,
    twin_pack=False,
    quick_pull=False,
    score_ahead=0,
    short_packet=False,
    pack_blend=False,
    fold_mask=False,
    relay_prefetch=False,
    pilot_burst=False,
    pilot_pair=False,
    relay_pilot=False,
    mask_pairs=False,
    hit_path=False,
    idle_bins=False,
    pilot_lanes=False,
    pilot_pool=False,
    pilot_tiles=False,
    band_cutoff=False,
    sparse_table=False,
    team_refine=False,
    rank_window=False,
    fused_window=False,
    source_order=False,
    direct_rank=False,
    pair_digits=False,
    retained_pairs=False,
    window_stream=False,
    pilot_bins=False,
    handoff_tail=False,
    balance_tail=False,
    relay_skew=False,
    local_pilot=False,
    aligned_loaders=False,
    isolated_loaders=False,
    key_masks=False,
    pipeline_ready=False,
    multicast_tiles=False,
    multicast_after=0,
    detach_at=0,
    screen_rows=False,
    overlay=None,
    chain_relay=False,
    short_chain=False,
    feed_ahead=False,
    resident_four=False,
    split_feed=False,
    balance_readers=False,
    resident_early=False,
    dense_pages=False,
    resident_bins=False,
    kv_workspace=None,
    carry_kv=False,
    tail_order=False,
    quick_local=False,
    resident_append=False,
):
    """Return a prefill invocation. The first absolute position comes from pos[0,0]."""
    assert row_offset >= 0
    if metadata is not None:
        assert metadata.shape[-1] >= 3 and metadata.dtype == ttnn.int32
        pos = metadata
    tokens = projected.shape[-2] if tokens is None else tokens
    assert 0 < tokens <= min(projected.shape[-2], out.shape[-2])
    assert projected.shape[-1] == 2304 and out.shape[-1] == 1024
    assert ik_cache.shape[-1] == 128
    assert block_size > 0 and pos.shape[-1] <= 512
    assert timing is None or (timing.shape[-1] == 16 and timing.shape[-2] >= tokens)
    assert selected is None or (selected.shape[-1] == 2048 and selected.shape[-2] >= tokens)
    grid = mesh.compute_with_storage_grid_size()
    assert queries in (1, 2, 4, 8)
    if queries == 8:
        assert compact and shards in (4, 6, 8)
    pt_bytes = table.shape[-1] * 4
    if shards == 6:
        assert queries == 8 and own_queries
    assert shards in (1, 2, 4, 6, 8) and shards <= 2 * queries
    if shards > 1:
        assert fabric
    elif not own_queries:
        queries = min(queries, 2 if tokens < 440 or (fabric and pt_bytes > 65536) else 4)
    ranks = 4 if fabric else 1
    cluster = ranks * queries
    n = min(110, worker_limit, grid.x * grid.y - int(fabric), (tokens + cluster - 1) // cluster * shards)
    n = min(n + (-n % shards), min(worker_limit, grid.x * grid.y - int(fabric)) // shards * shards)
    assert n > 0
    if own_queries:
        assert fabric and n // shards * cluster == tokens
        assert tokens <= 512
    if share_short:
        assert short_direct and split_direct and tokens == 384 and queries == shards == 4
        assert not multicast_after
        multicast_halves = True
    assert not (multicast_quarters and (multicast_halves or multicast_tiles))
    multicast_index |= multicast_quarters or multicast_halves or multicast_tiles
    if multicast_after:
        assert 0 < multicast_after <= 131072 and multicast_after % 64 == 0
        multicast_index = True
    if striped_tail:
        assert multicast_index and queries == 8 and shards == 6 and tokens == 512
        assert align_cutoff and global_cutoff and sample_threshold and split_index
        assert not (multicast_quarters or multicast_halves or multicast_tiles or consume_multicast)
        assert not (cache.TILED_INDEX or paired or share_short or half_index or four_slots)
        # The watermark is above the per-shard lengths in INFO. The loader
        # also reserves 416 KiB plus at most 64 KiB of ring prefetch
        # after its shared metadata and page table.
        assert pos.shape[-1] <= 128 and pt_bytes <= 196608 and table.shape[-1] * block_size <= 1049600
    if shared_tiles:
        assert multicast_index and queries == 8 and shards == 6 and tokens == 512
        assert overlap_loader and align_cutoff and global_cutoff and sample_threshold
        assert not (multicast_quarters or multicast_halves or multicast_tiles or consume_multicast)
        assert not (cache.TILED_INDEX or paired or four_slots or split_loaders or detach_at)
    if share_startup:
        assert shared_tiles and striped_tail and early_stream
        assert sample_threshold == 4 and not (pilot_histogram or detach_at)
    if fold_mask:
        assert not pack_blend
    if pack_blend or fold_mask:
        assert mask_pairs and peer_signals and lookahead and prefetch_index
        assert n == 96 and queries == 8 and shards == 6 and tokens == 512 and split_index
        assert pilot_bins and sample_threshold == 4 and not pilot_histogram
        assert not (paired or retained_pairs or relay_pilot or share_startup or sfpu_keys)
    if twin_pack:
        twin_score = True
    if twin_score:
        assert not (pack_blend or fold_mask)
        assert short_packet and pilot_bins and sample_threshold == 4 and not pilot_histogram
        assert not (preload_scores or sfpu_keys)
    if resident_append:
        assert resident_four and hit_path
    if resident_bins:
        assert resident_four and idle_bins
    if resident_early:
        assert resident_four and window_stream and key_masks
    if resident_four:
        # Four query groups score a common pair of pages per worker.
        # Keep the ordinary single-reader program for private segments.
        assert twin_score and short_packet and mask_pairs and shared_tiles
        assert relay_ring and peer_signals and dual_sender and aligned_loaders
        assert pilot_bins and sample_threshold == 4 and pilot_tail == 81920
        assert blend_and_screen and split_index and fast_cutoff
        assert not (chain_relay or short_chain or score_ahead or quick_pull)
        assert not (relay_pilot or relay_prefetch or share_startup or pilot_burst)
        assert not (retained_pairs or spaced_cutoff or fifth_cutoff or pilot_histogram)
        assert not (half_index or half_attention or burst or kv_slots or local_kv or local_index)
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
        assert (tokens, n, queries, shards, ring_pairs, ranks) == (512, 96, 8, 6, 3, 4)
    if short_chain:
        # Reuse the original three TEMP slots. Eight short score
        # packets fit while the loader advances to the next group.
        assert short_packet and not (chain_relay or score_ahead)
        assert pilot_bins and sample_threshold == 4 and pilot_tail == 81920
        assert not (retained_pairs or spaced_cutoff or fifth_cutoff or pilot_histogram)
    if chain_relay or short_chain:
        assert relay_ring and peer_signals and dual_sender and aligned_loaders and not isolated_loaders
        assert score_ahead == (0 if short_chain else 24)
        assert relay_depth == 1 and mask_pairs and not (quick_pull or pilot_burst)
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
        assert not (relay_pilot or relay_prefetch or share_startup or paired)
        assert (grid.x, grid.y) == (11, 10)
        chain_slots = 3 if short_chain else 8
    if score_ahead:
        assert score_ahead in (24, 48, 96) and mask_pairs and pilot_tail == 81920
        assert pilot_bins and sample_threshold == 4 and not (pilot_histogram or fifth_cutoff or spaced_cutoff)
    if balance_readers:
        assert peer_signals and aligned_loaders and relay_ring and dual_sender and split_index
        assert not (chain_relay or short_chain or resident_four or dual_ring or share_short)
        assert (tokens, n, queries, shards, ring_pairs, ranks) == (512, 96, 8, 6, 3, 4)
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
    if split_feed:
        assert feed_ahead and peer_signals and aligned_loaders and relay_ring
        assert not (chain_relay or short_chain or dual_ring or relay_pilot or pilot_burst or share_startup)
        assert (tokens, n, queries, shards, ring_pairs, ranks) == (512, 96, 8, 6, 3, 4)
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
    if feed_ahead:
        assert relay_ring and ring_pairs == 3 and shared_tiles
        assert n == 96 and queries == 8 and shards == 6 and tokens == 512 and split_index
    buffered_scores = relay_workspace is not None and bool(score_ahead)
    if relay_workspace is not None:
        assert relay_depth == 3 and relay_ring and ring_pairs == 3 and multicast_index
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
        assert not (quick_pull or relay_pilot or pilot_burst or relay_prefetch)
        if buffered_scores:
            assert score_ahead == 24 and short_packet
            assert not (chain_relay or short_chain or resident_four or four_slots or half_attention)
    if quick_pull or short_packet or score_ahead or relay_depth != 1:
        assert relay_depth in (1, 3)
        assert mask_pairs and peer_signals and lookahead and prefetch_index
        assert n == 96 and queries == 8 and shards == 6 and tokens == 512 and split_index
        assert not (relay_pilot or retained_pairs or share_startup or paired)
    if retained_pairs:
        assert mask_pairs
    if sparse_table:
        assert relay_ring and window_stream and sample_threshold == 4
        assert n == 96 and queries == 8 and shards == 6 and tokens == 512 and split_index
        assert not (local_index or local_kv or relay_pilot or share_startup)
    if pilot_tiles:
        assert pilot_pool and pilot_lanes and short_packet
        assert not (fast_tiles or pilot_pair or relay_pilot or pilot_burst)
        assert kv.shape[-1] == 512 and kv.dtype == ttnn.bfloat16
    if pilot_pool:
        assert not (pilot_burst or relay_pilot or share_startup or peer_index or local_index)
        assert not (local_kv or retained_pairs or paired or cache.TILED_INDEX)
        assert tokens == 512 and queries == 8 and shards == 6 and n == 96
    if band_cutoff:
        assert not idle_bins
    if pilot_pool or pilot_lanes or band_cutoff:
        assert mask_pairs and peer_signals and lookahead and prefetch_index
        assert not (retained_pairs or relay_prefetch)
        assert fast_cutoff and pilot_bins and sample_threshold == 4 and pilot_tail == 81920
        assert not (lane_cutoff or fifth_cutoff or spaced_cutoff or pilot_histogram)
    if idle_bins:
        assert fast_cutoff and pilot_bins and sample_threshold == 4 and pilot_tail == 81920
        assert not (lane_cutoff or fifth_cutoff or spaced_cutoff or pilot_histogram)
    if idle_bins or hit_path:
        assert mask_pairs and peer_signals and lookahead and prefetch_index
        assert not (retained_pairs or relay_prefetch)
    if mask_pairs:
        assert relay_ring and pair_stream and window_stream and key_masks
        assert screen_rows and probe is None and not (relay_prefetch or preload_scores or split_suffix)
    if pilot_pair:
        assert pilot_burst
    if pilot_burst:
        assert relay_ring and peer_signals and window_stream and pilot_bins and key_masks and mask_pairs
        assert lookahead and prefetch_index and sample_threshold == 4
        assert not (relay_pilot or relay_prefetch or share_startup or pilot_histogram or retained_pairs or sparse_table)
    if relay_pilot:
        assert relay_ring and peer_signals and window_stream and pilot_bins and key_masks
        assert not (relay_prefetch or share_startup or pilot_histogram)
    if relay_prefetch:
        assert relay_ring and peer_signals and lookahead and prefetch_index
    if peer_signals:
        assert relay_ring
    if relay_ring:
        assert flow_ring and ring_pairs == 3 and shared_tiles and striped_tail
        assert split_merge and not (defer_tail or dual_ring)
    if dual_ring:
        assert flow_ring and shared_tiles and striped_tail and ring_pairs in (2, 3)
        assert not (expand_compact or share_startup)
    if ring_pairs:
        assert ring_pairs in (2, 3) and shared_tiles and striped_tail and early_stream
        assert split_kv and not (share_startup or detach_at or pipeline_ready or expand_compact)
        assert block_size % 32 == 0 and pt_bytes <= 131200
    if aligned_loaders:
        assert striped_tail
    if isolated_loaders:
        assert aligned_loaders and ring_pairs and not (dual_ring or relay_ring or share_short)
    if key_masks:
        assert sample_threshold == 4 and pilot_carry and pilot_tail and blend_and_screen and screen_bands
        assert align_cutoff and global_cutoff and split_index and prefetch_index and lookahead
        assert not (row_max or screen_octets or half_index or four_slots or paired or cache.TILED_INDEX)
    if pipeline_ready:
        assert overlap_loader and queries == 8 and shards == 6 and not multicast_quarters
    if split_loaders:
        assert multicast_index and queries == 8 and shards == 6
        assert not (multicast_quarters or multicast_tiles)
    if multicast_index:
        if not share_short:
            assert tokens == 512 and queries == 8 and shards == 6 and split_index and prefetch_index and trim_merge
        assert n == 96 and own_queries and lookahead and block_size % 32 == 0
        assert not (burst or peer_index or tagged_index or probe)
        assert not cache.TILED_INDEX or tiled_scan
        if paired:
            # Paired scoring needs a three-page lookahead for the NCRISC
            # consumer. Only the aligned, raw-page long stream uses it.
            assert queries == 8 and shards == 6 and screen_rows and align_cutoff
            assert multicast_after == 32768 and not (multicast_tiles or fifth_cutoff or spaced_cutoff)
        assert grid.x >= 11 and grid.y >= 10
        # Each group shares a single loader and an acknowledgement
        # counter per slot. Minimize sends across physical NoC gaps.
        shape = [[(x, y) for y in (2 * s, 2 * s + 1) for x in range(8)] for s in range(5)]
        shape.append([(x, y) for y in range(8) for x in (8, 9)])

        if share_short:
            # Reshape the same 12 eight-worker strips for 24 query
            # groups on each of four context shards.
            strips = [rect[start : start + 8] for start in (0, 8) for rect in shape]
            shape = [[point for strip in strips[s::4] for point in strip] for s in range(4)]
        readers = 4 if multicast_quarters else 8 if multicast_halves else 16
        lanes = n // shards

        if aligned_loaders:
            mapping = {
                (x, y): mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x in range(11) for y in range(10)
            }

            def map_worker(c):
                return mapping[c.x, c.y]

        else:
            map_worker = mesh.worker_core_from_logical_core

        def plan(transpose, spare=10):
            destinations = []
            groups = []
            for rect in shape:
                members = [ttnn.CoreCoord(y, x) if transpose else ttnn.CoreCoord(x, y) for x, y in rect]
                if spare != 10:
                    # In this orientation the last two rows already
                    # contain the striped readers and both senders.
                    members = [ttnn.CoreCoord(c.x + int(c.y < 8 and c.x >= spare), c.y) for c in members]
                groups.append(members)
            for start in range(0, lanes, readers):
                for group in groups:
                    points = [(c.x, c.y) for c in map(map_worker, group[start : start + readers])]
                    destinations.append(_destinations(points))
            targets = destinations[:5] if aligned_loaders else destinations
            cost = (max(map(len, targets)), sum(map(len, targets)))
            return cost, groups, destinations

        cost, groups, destinations = min((plan(False), plan(True)), key=lambda layout: layout[0])
        loader_column = 10
        if aligned_loaders:
            # The striped readers use unicast, so choose a column that
            # minimizes packets for just the five multicast rectangles.
            for column in range(9, -1, -1):
                if cost == (1, 5):
                    break
                candidate, readers_by_shard, routes = plan(True, column)
                if candidate < cost:
                    cost, groups, destinations = candidate, readers_by_shard, routes
                    loader_column = column
        workers = [group[g] for g in range(lanes) for group in groups]
        loaders = [ttnn.CoreCoord(10, 2 * s) for s in range(5)] + [ttnn.CoreCoord(8, 8)]
        if multicast_quarters or multicast_halves or striped_tail:
            loaders.extend([ttnn.CoreCoord(10, 2 * s + 1) for s in range(4)])
            loaders.extend([ttnn.CoreCoord(8, 9), ttnn.CoreCoord(9, 8)])
        if striped_tail:
            # Keep the same physical assignment for the first six
            # sources so their relay and multicast runs are comparable.
            if isolated_loaders:
                from ...scan_layout import strips

                rectangles, locations = strips([mapping[x, 0].x for x in range(11)])
                groups = [[ttnn.CoreCoord(x, y) for x, y in group] for group in rectangles]
                loaders = [ttnn.CoreCoord(x, y) for x, y in locations]
                workers = [group[g] for g in range(lanes) for group in groups]
                destinations = []
                for j, group in enumerate(groups[:5]):
                    source = map_worker(loaders[j])
                    physical = [(c.x, c.y) for c in map(map_worker, group)]
                    direction = -1 if j % 2 else 1
                    assert all(direction * (x - source.x) >= 0 and direction * (y - source.y) > 0 for x, y in physical)
                    destinations.append(_destinations(physical))
            elif loader_column != 10:
                loaders = [ttnn.CoreCoord(loader_column, c.y) if c.x == 10 and c.y < 8 else c for c in loaders]
            assert len(loaders) == 12 and len({(c.x, c.y) for c in workers + loaders}) == n + 12
            if relay_ring:
                # One loader per shard, with each reader retaining a
                # different page. Only the ready counter is multicast.
                loaders = loaders[:shards]
                if chain_relay or short_chain:
                    # Six disjoint unicast paths. The final two positions
                    # remain the fabric senders. Each 18-core interval
                    # contains one loader, 16 readers and a spare for W1.
                    path = [ttnn.CoreCoord(x if y % 2 else 10 - x, y) for y in range(10) for x in range(11)]
                    groups, loaders, destinations, directions = [], [], [], {}
                    for shard, index in enumerate((1, 0, 3, 4, 2, 5)):
                        strip = path[18 * index : 18 * (index + 1)]
                        points = strip[:17]
                        assert int(points[0].x > points[1].x) == shard % 2
                        loaders.append(points[0])
                        groups.append(points[1:])
                        for a, b in zip(points[1:], points[2:]):
                            assert abs(a.x - b.x) + abs(a.y - b.y) == 1
                            directions[a.x, a.y] = int(b.x + b.y < a.x + a.y)
                        # The terminal reader has no outgoing payload.
                        directions[points[-1].x, points[-1].y] = 1
                        destinations.append(_destinations([(c.x, c.y) for c in map(map_worker, points[1:])]))
                    workers = [group[g] for g in range(lanes) for group in groups]
                    assert len(directions) == n and len(set((c.x, c.y) for c in workers + loaders)) == n + shards
            else:
                # Seven producers serve the final shard.
                striped = loaders[5:]
                assert len(striped) == 7
                stripe_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in striped])
                stripe_xy = [(c.x << 16) | c.y for c in map(mesh.worker_core_from_logical_core, striped)]
                loaders = loaders[:5]
                destinations = destinations[:5]
        loader_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in loaders])
        loader_xy = [(c.x << 16) | c.y for c in map(mesh.worker_core_from_logical_core, loaders)]
        # Each stream handles one shard for a consecutive set of query groups.
        # A second pass through the loaders uses their opposite data mover.
        sources = [loader_xy[(i % shards + (i // (shards * readers)) * shards) % len(loaders)] for i in range(n)]
        if striped_tail and not relay_ring:
            # The tail uses the full stripe_xy argument array. Keep the
            # original source field pointing at the first of its ports.
            sources[5::6] = [stripe_xy[0]] * lanes
        sender = ttnn.CoreCoord(10, 9)
    else:
        workers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n)]
        sender = ttnn.CoreCoord(n % grid.x, n // grid.x)
    physical = [mesh.worker_core_from_logical_core(c) for c in workers]
    peers = [(c.x << 16) | c.y for c in physical]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    exchange = None
    staging = cores
    if multicast_index:
        staging = cores.merge(loader_cores)
        if striped_tail:
            if not relay_ring:
                staging = staging.merge(stripe_cores)
            assert not staging.contains(sender)
    shared = staging
    if fabric:
        from .fabric import Exchange

        second = None
        if dual_sender:
            short = short_direct and queries == shards == 4
            long = queries == 8 and shards == 6 and tokens == 512
            assert own_queries and n == 96 and (short or long)
            assert n + 2 <= grid.x * grid.y and not peer_index
            second = ttnn.CoreCoord(9, 9) if multicast_index else ttnn.CoreCoord((n + 1) % grid.x, (n + 1) // grid.x)
            assert not staging.contains(second)
        exchange = Exchange(mesh, sender, peers, second)
        shared = staging.merge(exchange.cores)
    # Both fabric directions need private semaphores on the sender.
    # The five extra multicast counters belong only to the local scan.
    sems = [
        ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, staging if multicast_index and i >= 8 else shared, 0)
        for i in range(
            13
            if multicast_index
            else (
                9
                if peer_index
                else 8
                if share_cutoff
                else 7
                if parallel_select
                else 6
                if shards > 1
                else (5 if fabric else 2)
            )
        )
    ]

    if spare_kv:
        assert local_kv and local_index and dual_sender and parallel_select and not kv_slots
        assert not (cold_segments or multicast_index or share_cutoff or peer_index or overlay or probe is not None)
        assert len(sems) == 7 and pos.shape[-1] <= 64 and (grid.x, grid.y) == (11, 10)
        helpers = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n + 2, grid.x * grid.y)]
        assert len(helpers) == 12 and not any(shared.contains(c) for c in helpers)
        helpers_xy = [(c.x << 16) | c.y for c in map(mesh.worker_core_from_logical_core, helpers)]
        helper_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in helpers])
        sems.append(ttnn.SemaphoreDescriptor(7, ttnn.CoreType.WORKER, staging.merge(helper_grid), 0))

    # Cache insertion completes on all cores before IQ or QK can start.
    # BRISC releases SORT and CUTOFF when it publishes IDS. TRISC reads
    # scores through softmax, then reuses the allocation for value tiles.
    # All three stages finish before BRISC consumes the last output.
    aliases = {16: [33, 13], 18: [8]}
    if pilot_tiles:
        # PACK stages each reader's fifteen pages above the two
        # histogram halves of CUTOFF before the first score.
        aliases[16].append(59)
    if pilot_burst or pilot_tiles:
        # Pilot histograms live in CUTOFF. Reuse the inactive 128 KiB
        # SORT/PROBS region until the pilot's last raw score has drained.
        aliases[18].append(57)
    if key_masks:
        aliases[41] = [42]
    temp_tiles = (8 if local_kv else 4) + (pt_bytes + 2047) // 2048
    if ring_pairs:
        # The page table is live up to the first multicast. Reuse TEMP
        # for whole groups, then restore the table before the merge.
        slots = chain_slots if chain_relay or short_chain else (3 if ring_pairs == 3 else 5)
        ring_tiles = ring_pairs * 8 * slots
        assert temp_tiles <= ring_tiles
        temp_tiles = ring_tiles
        aliases[1] = [43]
    if params is not None:
        for norm, base in enumerate((4, 2, 23, 5, 7, 17, 19, 20, 6), start=24):
            aliases[base] = [norm]

    if split_kv:
        assert own_queries
        if kv.shape[-1] == 512:
            aliases[12] = [36]
    if expand_compact:
        assert own_queries and split_kv and kv.shape[-1] == 272
        assert n == 96 and tokens == 512 and queries == 8 and shards == 6
        assert pt_bytes >= 131072 and block_size % 32 == 0 and not (local_kv or local_index)
        aliases[1] = [52]
        aliases[12] = [55]
    if kv_pairs:
        assert split_kv and kv.shape[-1] == 272
        block_qk = True
    if block_qk:
        assert own_queries
        aliases[18].append(35)
    if split_index:
        assert queries == 8 and compact and n // shards * cluster >= tokens
    if split_merge:
        assert trim_merge and split_index
        aliases[0] = [37, 38]
    small_suffix = split_suffix and short_direct and (tokens, n, queries, shards) in ((128, 64, 2, 4), (256, 64, 2, 2))
    if small_suffix:
        assert not split_direct
        split_direct = True
    elif split_direct:
        assert (direct or (short_direct and queries == shards == 4)) and not split_index
    if split_index or split_direct:
        aliases.setdefault(7, []).append(34)

    # With one epoch, all index tiles have drained before IDS lets
    # NCRISC write the first Q or KV row. Preserve IQ_RM and WEIGHTS
    # in place for near-cutoff rescoring. Keep a separate K_T when
    # paired scoring uses it before SORT is released. With paired
    # multicast, IK (reusing DATA) has room for both pages instead.
    reuse = {}
    if n // shards * cluster >= tokens:
        reuse = {3: 20, 5: 10, 6: 12, 7: 21, 11: 20}
        if burst or tagged_index or peer_index:
            reuse.update({5: 12, 6: 10})
        if not paired or multicast_index:
            reuse[23] = 18
    if four_slots:
        assert multicast_index and queries == 8 and shards == 6 and tokens == 512
        assert not (multicast_quarters or multicast_tiles or half_index or half_attention or paired)
        # A private four-tile IQ releases the complete 64 KiB of SUMS
        # for the multicast ring. Q remains aliased after the scan.
        assert reuse[3] == 20
        del reuse[3]
    if consume_multicast:
        assert four_slots and not detach_at and not (cache.TILED_INDEX or fast_tiles)
        assert align_cutoff and global_cutoff and sample_threshold and prefetch_index and lookahead
        assert split_index and not (burst or tagged_index or peer_index)
        # A 32-tile input alias spanning the four 16 KiB multicast slots.
        aliases.setdefault(20, []).append(39)
    for earlier, later in reuse.items():
        aliases.setdefault(later, []).extend([earlier, *aliases.pop(earlier, ())])

    if split_feed:
        # On loaders SUMS is free until both inputs have been
        # tilized and the last relay transfer has drained. The
        # two raw slots and the subsequent W2 alias never overlap.
        aliases[20].append(44)
    if buffered_scores:
        # With the relay in decode staging, the 64 KiB of SUMS can hold
        # 32 short LOGITS pages until IDS. Move the single IQ and the
        # saved suffix to OUT. Keep normalization aliases 28 and 31 in
        # their original, disjoint allocations.
        assert reuse[3] == 20 and reuse[7] == 21 and reuse[11] == 20
        aliases[20].remove(3)
        aliases[21].append(3)
        for index in (7, 34):
            aliases[21].remove(index)
            aliases[20].append(index)

    if resident_four:
        # After both private score readers drain, use the complete 144 KiB
        # table area and the inactive 32 KiB DATA area until the suffix.
        assert temp_tiles == 72 and aliases[1] == [43]
        assert reuse[5] == 10 and reuse[6] == 12 and reuse[7] == 21
        aliases[1].append(53)
        aliases[12].append(54)
    if four_consume:
        assert parallel_select and interleave_rows and local_index and short_direct
        assert pos.shape[-1] <= 256 and not scan_epochs
        assert tokens == 384 and n == 96 and queries == shards == 4 and kv.shape[-1] == 512
        assert not (half_index or half_attention or sfpu_keys or sample_threshold or cold_segments)
        # UNPACK retains one previous LOGITS page via a third credit queue
        # in the same 16 KiB allocation. No additional tile storage.
        assert 7 in aliases[21] and 34 in aliases[21]
        aliases[21].append(54)

    if dense_pages:
        assert dense_groups and local_kv and local_index and not (cold_segments or kv_slots or spare_kv)
        assert not (half_index or half_attention or fast_tiles or block_qk or pv_row or resident_four or four_consume)
        assert reuse[6] == 12 and reuse[23] == 18
        # Dense uses neither the selector nor IK. CB53 holds the raw
        # 32 x 512 page before tilization into IK. K_T and its second
        # writer use the same storage as CB53 only after the barrier.
        aliases[18].extend((53, 55))
        aliases[52] = [56]  # Two independent producers for the V blocks.

    tail_six = overlay.tail if overlay is not None else 0
    has_down = tail_six and overlay.down
    if tail_six:
        assert overlay.gate and relay_ring and shared_tiles and ring_pairs == 3
        assert not (dual_ring or relay_pilot)
    if has_down:
        # Fresh FIFO counters for W2 on retired loaders. Storage is
        # shared with these allocations. In order: 32 or 96 input,
        # 48 weight, 192 tiled, 16 output.
        for src, alias in ((20, 48), (39, 49), (40, 50), (9, 51)):
            aliases.setdefault(src, []).append(alias)

    def cb(index, tiles, fp=False):
        page = 4096 if fp else 2048
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=index, data_format=ttnn.float32 if fp else ttnn.bfloat16, page_size=page
        )
        formats = [fmt]
        for alias in aliases.get(index, ()):
            if resident_four and alias == 54:
                assert index == 12 and tiles == 16
                formats.append(
                    ttnn.CBFormatDescriptor(
                        buffer_index=alias,
                        data_format=ttnn.float32,
                        page_size=2048,
                        tile=ttnn.TileDescriptor(ttnn.Tile([16, 32])),
                    )
                )
                continue
            if short_packet and alias in (7, 34):
                # Preserve the physical allocation of both LOGITS aliases.
                if buffered_scores:
                    assert index == 20 and tiles == 16 and fp
                else:
                    assert index == 21 and tiles == out_tiles
                if score_ahead:
                    assert tiles * page == (score_ahead + 8) * 2048
                else:
                    assert tiles * page == 16384
                formats.append(
                    ttnn.CBFormatDescriptor(
                        buffer_index=alias,
                        data_format=ttnn.float32,
                        page_size=2048,
                        tile=ttnn.TileDescriptor(ttnn.Tile([16, 32])),
                    )
                )
                continue
            wide = alias in (7, 28, 29, 30, 31, 33, 34, 54)
            formats.append(
                ttnn.CBFormatDescriptor(
                    buffer_index=alias,
                    data_format=ttnn.float32 if wide else ttnn.bfloat16,
                    page_size=4096 if wide else 2048,
                )
            )
        # A single epoch starts both IQ and Q at the base of CB20.
        # Their independent BF16 tile descriptors share the same alias.
        if (index == 20 and (half_index or half_attention)) or (index == 18 and half_attention):
            formats.append(
                ttnn.CBFormatDescriptor(
                    buffer_index=53 if index == 20 else 54,
                    data_format=ttnn.bfloat16,
                    page_size=1024,
                    tile=ttnn.TileDescriptor(ttnn.Tile([16, 32])),
                )
            )
        target = shared if index == 9 else staging if index in (0, 1, 20) else cores
        if spare_kv and index in (9, 0, 1):
            # Common base addresses through INFO on workers and helpers.
            target = target.merge(helper_grid)
        elif spare_kv and index == 56:
            target = helper_grid
        if dual_ring and index in (49, 50, 51, 52):
            target = loader_cores
        elif dual_ring and index in (39, 40):
            target = stripe_cores
        elif index in (39, 40) and (striped_tail or shared_tiles):
            target = loader_cores if shared_tiles else stripe_cores
            if striped_tail and shared_tiles and not relay_ring:
                target = target.merge(stripe_cores)
        if multicast_tiles and index in (39, 40):
            target = loader_cores
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=target, format_descriptors=formats)

    stripe = {1: 30720, 2: 26624, 4: 14336, 8: 6144}[queries]
    local_rows = (queries + shards - 1) // shards
    slots = local_rows if queries == 8 else queries
    # The grouped reader holds at most score_ahead + 7 scores.
    # Unless buffered separately, OUT uses this allocation in complete
    # groups of eight BF16 tiles after both LOGITS aliases have drained.
    out_tiles = 8 if buffered_scores or not score_ahead else (score_ahead + 8) * (1 if short_packet else 2)
    cbs = [
        # Keep the ID exchange CB first, with one common base address.
        cb(9, 4 * (slots + local_rows if own_queries else max(ranks, cluster // shards))),
        # The multicast sources and destinations use identical L1 offsets.
        # A credit may cover three adjacent blocks. Keep SUMS a
        # multiple of 16 FP32 tiles for the 32-tile BF16 W2 alias.
        *([cb(20, 16 if relay_workspace is not None else 16 * relay_depth, True)] if multicast_index else []),
        cb(0, 1),
        cb(1, temp_tiles),
        cb(2, 4),
        cb(4, 1),
        cb(10, 8),
        cb(12, 8 * (kv_slots or 2)),
        cb(14, 1),
        cb(15, 1),
        cb(16, 64, True),
        cb(17, 1, True),
        cb(18, 64),
        cb(19, 1, True),
        *([] if multicast_index else [cb(20, 16, True)]),
        cb(21, out_tiles),
        cb(22, 1),
    ]
    for index, tiles in ((3, 4), (5, 8), (6, 4), (7, 2), (11, 8), (23, 8)):
        if index not in reuse:
            cbs.append(cb(index, tiles, index == 7))
    if relay_workspace is not None:
        # Use one common address, including on the loaders that post
        # remote writes using their local CB base. No new static CB.
        from ...moe.ahead import PAGES

        assert PAGES >= 60 and relay_workspace.dtype == ttnn.bfloat16
        assert tuple(relay_workspace.shape) == (1, 1, 32, 32 * PAGES * grid.x * grid.y)
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(58, relay_workspace, 0, 60 * 2048, staging))
    cache_options = cache.configure(kv, cores, cbs, 8 if fabric and not split_kv else 16, peer=36 if split_kv else None)
    if direct_workspace is not None:
        from ...moe.ahead import PAGES

        assert parallel_select and four_scatter and short_direct and split_suffix
        assert (tokens, n, queries, shards) == (384, 96, 4, 4)
        assert not (four_consume or multicast_index or paired or early_direct or relay_workspace is not None)
        assert reuse[3] == reuse[11] == 20 and not (half_index or half_attention)
        assert PAGES >= 72 and direct_workspace.dtype == ttnn.bfloat16
        assert tuple(direct_workspace.shape) == (1, 1, 32, 32 * PAGES * grid.x * grid.y)
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(58, direct_workspace, 0, 72 * 2048, cores))
        cache_options.append(("NEMO_WIDE_DIRECT", "1"))
    if cache.TILED_INDEX:
        assert block_size % 32 == 0
        cache_options.append(("TILED_INDEX_CACHE", "1"))
    if tiled_scan:
        assert cache.TILED_INDEX and block_size % 32 == 0 and queries == 8 and shards == 6
        assert split_index and own_queries and n == 96 and tokens == 512
        assert not (multicast_tiles or paired or burst or tagged_index or peer_index or local_index or interleave_rows)
        cache_options.append(("TILED_SCAN", "1"))
    tensors = [projected, pos, table, kv, ik_cache, out]
    if own_queries:
        cache_options.append(("OWN_QUERIES", "1"))
    if split_direct:
        cache_options.append(("SPLIT_DIRECT", "1"))
    if split_kv:
        cache_options.append(("SPLIT_KV", "1"))
    if fast_compact:
        assert queries == 8 and shards == 6 and own_queries and split_kv
        assert kv.shape[-1] == 272 and not fast_tiles
        cache_options.append(("FAST_PACKED_TILES", "1"))
    if fast_tiles:
        assert short_direct and queries == shards == 4 and not (paired or cache.TILED_INDEX)
        cache_options.append(("FAST_TILES", "1"))
    if half_index or half_attention:
        assert short_direct and queries == shards == 4 and n == 96 and tokens == 384 and not paired
        assert reuse[3] == reuse[11] == 20
        if half_index:
            cache_options.append(("HALF_INDEX", "1"))
        if half_attention:
            cache_options.append(("HALF_ATTENTION", "1"))
    if local_index:
        assert local_index in (1, 2, 4, 8)
        assert not (cache.TILED_INDEX or peer_index or multicast_index or paired or burst or tagged_index)
        assert block_size % 32 == 0 and tokens == 384 and n == 96 and own_queries
        assert parallel_select and split_direct and short_direct and queries == shards == 4
        cache_options.append(("LOCAL_INDEX", str(local_index)))
    if kv_slots:
        assert kv_slots in (2, 4) and local_kv and not tagged_index and n // shards * cluster == tokens
        cache_options.append(("NEMO_KV_SLOTS", str(kv_slots)))
    if local_kv:
        assert split_kv and short_direct and queries == shards == 4 and n == 96 and tokens == 384
        assert not paired and kv.shape[-1] == 512 and pt_bytes <= 32768
        # Pay for two additional 16 KiB queue slots from the local
        # KV copies. Neither the CB high water nor DRAM capacity changes.
        cbs.append(cb(52, 48 if kv_slots == 4 else 64))
        cache_options.append(("LOCAL_KV", "1"))
    if carry_kv:
        assert kv_workspace is not None and metadata is not None and row_offset in range(640, 4096, 384)
    if kv_workspace is not None:
        from ...moe.ahead import PAGES

        assert local_kv and local_index == 4 and parallel_select and split_kv
        assert not (cold_segments or kv_slots or spare_kv or multicast_index or paired)
        assert direct_workspace is relay_workspace is overlay is None
        assert PAGES == 80 and kv_workspace.dtype == ttnn.bfloat16
        assert tuple(kv_workspace.shape) == (1, 1, 32, 32 * PAGES * grid.x * grid.y)
        cbs.append(ttnn.cb_descriptor_from_sharded_tensor(58, kv_workspace, 0, PAGES * 2048, cores))
        cache_options.append(("NEMO_HELD_KV", "1"))
    if spare_kv:
        cbs.append(cb(56, 320))
        cache_options.append(("NEMO_SPARE_KV", "1"))
    if dense_pages:
        cache_options.append(("NEMO_DENSE_PAGES", "1"))
    if quick_local:
        assert local_kv and local_index == 4 and pipe_kv and pos.shape[-1] <= 64
        assert not (kv_slots or spare_kv or trim_merge or overlay is not None)
        cache_options.append(("NEMO_QUICK_LOCAL", "1"))
    if pipe_kv or row_exp:
        assert local_kv and not (cold_segments or kv_slots)
        if pipe_kv:
            cache_options.append(("NEMO_PIPE_KV", "1"))
        if row_exp:
            assert dense_groups
            cache_options.append(("NEMO_ROW_EXP", "1"))
    if kv_pairs:
        cache_options.append(("KV_PAIRS", "1"))
    if qk_row or pv_row:
        assert own_queries and not half_attention
        if qk_row:
            assert block_qk
            cache_options.append(("NEMO_QK_ROW", "1"))
        if pv_row:
            cache_options.append(("NEMO_PV_ROW", "1"))
    if block_qk:
        cache_options.append(("BLOCK_QK", "1"))
    if cold_segments:
        assert tokens == 512 and n == 64 and dense_groups and split_kv and block_size == 32
        assert kv.shape[-1] == 512 and metadata is not None and not row_offset
        assert tuple(metadata.shape) == tuple(table.shape) == (1, 32) and table.dtype == ttnn.int32
        cache_options.append(("NEMO_COLD_SEGMENTS", "1"))
    if dense_groups:
        assert own_queries and n * 8 >= tokens
        cache_options.append(("DENSE_GROUPS", "1"))
    if multicast_index:
        cache_options.extend([("MULTICAST_INDEX", "1"), ("MULTICAST_AFTER", str(multicast_after))])
    if early_stream:
        assert sample_threshold and align_cutoff and multicast_after == 32768
        assert not (spaced_cutoff or fifth_cutoff or multicast_quarters or multicast_halves or paired)
        cache_options.append(("EARLY_STREAM", "1"))
    if detach_at:
        assert 1024 <= detach_at <= 4000
        assert global_cutoff and align_cutoff and multicast_after and not multicast_tiles
        assert block_size * table.shape[-1] <= 1048576
        cache_options.append(("DETACH_AT", str(detach_at)))
    if multicast_quarters:
        cache_options.append(("MULTICAST_QUARTERS", "1"))
    if multicast_halves:
        cache_options.append(("MULTICAST_HALVES", "1"))
    if four_slots:
        cache_options.append(("FOUR_SLOTS", "1"))
    if consume_multicast:
        cache_options.append(("CONSUME_MULTICAST", "1"))
    if overlap_loader:
        assert multicast_index and not multicast_tiles
        cache_options.append(("OVERLAP_LOADER", "1"))
    if relay_ring:
        cache_options.append(("RELAY_RING", "1"))
        if pilot_burst:
            cache_options.append(("NEMO_PILOT_BURST", "1"))
        if relay_pilot:
            cache_options.append(("RELAY_PILOT", "1"))
    elif striped_tail:
        cache_options.append(("STRIPED_TAIL", "1"))
    if key_masks:
        cache_options.append(("KEY_MASKS", "1"))
        cbs.append(cb(41, 2))
    if shared_tiles:
        cache_options.append(("SHARED_TILES", "1"))
    if share_startup:
        cache_options.append(("SHARE_STARTUP", "1"))
    if ring_pairs:
        cache_options.append(("RING_PAIRS", str(ring_pairs)))
    if striped_tail or shared_tiles:
        cbs.extend([cb(39, 16 * max(1, ring_pairs)), cb(40, 3 * 16 * 4)])
    if multicast_tiles:
        cache_options.append(("MULTICAST_TILES", "1"))
        cbs.extend([cb(39, 16), cb(40, 16)])
    if adaptive_final:
        assert adaptive_compact and trim_merge
        cache_options.append(("ADAPTIVE_FINAL", "1"))
    if fast_tail:
        assert compact and split_merge and ordered_bits and canonical
        cache_options.append(("FAST_TAIL", "1"))
    if screen_octets:
        assert screen_rows and not (screen_bands or row_max or cache.TILED_INDEX) and block_size % 32 == 0
        cache_options.append(("SCREEN_OCTETS", "1"))
    if screen_bands:
        assert screen_rows and not row_max and block_size % 32 == 0
        assert not cache.TILED_INDEX or tiled_scan
        cache_options.append(("SCREEN_BANDS", "1"))
    if blend_and_screen:
        assert screen_bands and queries == 8 and not (row_max or screen_octets)
        cache_options.append(("BLEND_AND_SCREEN", "1"))
    if row_max:
        assert screen_rows
        cache_options.append(("ROW_MAX", "1"))
    if dual_sender:
        assert fabric
        cache_options.append(("DUAL_SENDER", "1"))
    if timing is not None and queries == shards == 4 and short_direct and not scan_profile:
        cache_options.append(("SHORT_TIMING", "1"))
    if parallel_select:
        assert short_direct and split_direct and queries == shards == 4
        cache_options.append(("PARALLEL_SELECT", "1"))
    if fast_scatter:
        assert parallel_select
        cache_options.append(("FAST_SCATTER", "1"))
    if four_scatter:
        assert fast_scatter and tokens == 384 and n == 96 and not cold_segments
        cache_options.append(("NEMO_FOUR_SCATTER", "1"))
    if zero_scatter:
        assert four_scatter
        cache_options.append(("NEMO_ZERO_SCATTER", "1"))
    if four_consume:
        cache_options.append(("NEMO_FOUR_CONSUME", "1"))
    if align_cutoff:
        assert multicast_index and screen_rows and share_cutoff
        cache_options.append(("ALIGN_CUTOFF", "1"))
    if global_cutoff:
        assert screen_rows and fine_cutoff and shards == 6
        cache_options.append(("GLOBAL_CUTOFF", "1"))
    if sample_threshold:
        assert global_cutoff and align_cutoff and split_index and adaptive_compact
        assert not (multicast_tiles or fifth_cutoff or peer_index or burst or tagged_index)
        assert queries == 8 and shards == 6 and (not cache.TILED_INDEX or tiled_scan)
        assert sample_threshold in (1, 2, 3, 4)
        cache_options.append(("SAMPLE_THRESHOLD", str(int(sample_threshold))))
    if pair_stream:
        assert shared_tiles and striped_tail and early_stream and blend_and_screen
        assert split_index and split_kv and not (paired or share_startup)
        cache_options.append(("PAIR_STREAM", "1"))
    if dual_ring:
        # Two complete groups in each of the two input and output
        # queues. The seven unicast sources still use CB39 and CB40.
        cache_options.append(("DUAL_RING", "1"))
        cbs.extend(cb(i, 16 * ring_pairs) for i in (49, 50, 51, 52))
    if flow_ring:
        assert ring_pairs in (2, 3) and shared_tiles and striped_tail
        cache_options.append(("FLOW_RING", "1"))
    if defer_tail:
        assert defer_tail in (8192, 16384, 20480) and window_stream and fast_cutoff and screen_rows
        assert sample_threshold == 4 and pilot_tail >= 65536 and not pilot_histogram
        cache_options.append(("DEFER_TAIL", str(defer_tail)))
    if window_stream:
        assert ring_pairs in (2, 3) and align_cutoff and early_stream
        cache_options.append(("WINDOW_STREAM", "1"))
    if pilot_bins:
        assert sample_threshold == 4 and fast_cutoff and blend_and_screen and not pilot_histogram
        assert not (paired or four_slots or cache.TILED_INDEX)
        cache_options.append(("PILOT_BINS", "1"))
    if relay_skew:
        assert mask_pairs and handoff_tail and local_pilot and pilot_bins and pilot_carry
        assert sample_threshold == 4 and pilot_tail == 81920 and not balance_tail
        assert not (retained_pairs or relay_pilot or pilot_histogram or share_startup)
        cache_options.append(("RELAY_SKEW", "1"))
    if balance_tail:
        assert striped_tail and early_stream and pilot_carry and pilot_tail == 81920 and sample_threshold == 4
        assert not (pilot_histogram or share_startup or key_masks or handoff_tail)
        cache_options.append(("BALANCE_TAIL", "1"))
    if handoff_tail:
        assert queries == 8 and tokens == 512 and shards == 6 and n == 96 and own_queries
        assert trim_merge and split_merge and split_index and compact and share_cutoff
        assert global_cutoff and align_cutoff and not (adaptive_final or split_suffix)
        cache_options.append(("HANDOFF_TAIL", "1"))
    if local_pilot:
        assert sample_threshold == 4 and pilot_carry and pilot_tail and not pilot_histogram
        cache_options.append(("LOCAL_PILOT", "1"))
    if pilot_histogram:
        assert sample_threshold == 4 and fast_cutoff and pilot_histogram in (4, 6, 8, 10, 12)
        cache_options.append(("PILOT_HISTOGRAM", str(pilot_histogram)))
    if pilot_carry:
        assert sample_threshold and fast_cutoff and queries == 8 and shards == 6
        assert tokens == 512 and n == 96 and own_queries
        cache_options.append(("PILOT_CARRY", "1"))
    if pilot_tail:
        assert pilot_carry and not (fifth_cutoff or spaced_cutoff)
        assert pilot_tail in (65536, 81920, 90112, 94208, 98304, 114688)
        cache_options.append(("PILOT_TAIL", str(pilot_tail)))
    if lane_cutoff:
        assert pilot_bins and handoff_tail and fast_cutoff and key_masks and not defer_tail
        cache_options.append(("LANE_CUTOFF", "1"))
    if fast_cutoff:
        assert global_cutoff and fine_cutoff
        cache_options.append(("FAST_CUTOFF", "1"))
    if fifth_cutoff:
        assert global_cutoff and align_cutoff and not spaced_cutoff
        cache_options.append(("FIFTH_CUTOFF", "1"))
    if spaced_cutoff:
        assert global_cutoff and align_cutoff
        cache_options.append(("SPACED_CUTOFF", "1"))
    if paired_counts:
        assert adaptive_compact and paired_counts in (1, 2)
        cache_options.append(("PAIRED_COUNTS", str(paired_counts)))
    if adaptive_compact:
        assert compact and split_index and queries == 8 and shards == 6 and canonical
        cache_options.append(("ADAPTIVE_COMPACT", "1"))
    if scan_epochs:
        assert scan_profile and multicast_index and global_cutoff and not fifth_cutoff
        assert timing is not None and timing.shape[-2] == tokens + 4 * n
        assert tokens == 512 and n == 96
        # Leave space for four 64-byte records in the unused tail of INFO.
        cache_options.append(("SCAN_EVENTS", "1536"))
    if scan_profile:
        assert timing is not None and own_queries and pos.shape[-1] <= 256
        assert not (peer_index or tagged_index)
        if short_direct:
            assert queries == shards == 4 and split_direct and not split_index
            cache_options.append(("SHORT_SCAN", "1"))
        else:
            assert queries == 8 and split_merge and share_cutoff and prefetch_index and not split_direct
        cache_options.append(("SCAN_PROFILE", "1"))
    if prefetch_index:
        assert split_index
        cache_options.append(("PREFETCH_INDEX", "1"))
    if split_merge:
        cache_options.append(("SPLIT_MERGE", "1"))
    if trim_merge:
        assert share_cutoff
        cache_options.append(("TRIM_MERGE", "1"))
    if fine_cutoff:
        assert share_cutoff
        cache_options.append(("FINE_CUTOFF", "1"))
    if share_cutoff:
        assert own_queries and split_index and shards in (4, 6)
        cache_options.append(("SHARED_CUTOFF", "1"))
    if split_index:
        cache_options.append(("SPLIT_INDEX", "1"))
    if refine is None:
        # Below this threshold the kernel uses the original FP32
        # score order. A raw-score probe must reflect that same order.
        refine = shards > 1 and table.shape[-1] * block_size >= 262144 and probe is None
    if pair_digits:
        assert split_merge and ordered_bits and canonical and shards in (4, 6) and own_queries
        cache_options.append(("NEMO_PAIR_DIGITS", "1"))
    if tail_order:
        assert rank_window and handoff_tail and split_merge and trim_merge and ordered_bits
        assert not (source_order or fused_window or direct_rank or pair_digits)
    if source_order:
        assert fused_window and ordered_bits
    if direct_rank:
        assert not (fused_window or source_order)
    if fused_window or direct_rank:
        assert rank_window and team_refine and mask_pairs and peer_signals
        assert compact and trim_merge and sample_threshold == 4 and not fast_tail
    if team_refine or rank_window:
        assert relay_ring and handoff_tail and tokens == 512 and queries == 8 and shards == 6 and n == 96
        assert split_index and split_merge and own_queries and local_refine and four_head_refine
        assert not (tiled_scan or cache.TILED_INDEX or retained_pairs or four_scatter)
        if team_refine:
            cache_options.append(("NEMO_TEAM_REFINE", "1"))
        if rank_window:
            assert not fast_tail
            cache_options.append(("NEMO_RANK_WINDOW", "1"))
    if local_refine:
        assert refine and split_merge and ordered_bits and canonical
        cache_options.append(("LOCAL_REFINE", "1"))
    if refine:
        assert shards > 1 and probe is None
        cache_options.append(("REFINE_INDEX", "1"))
        if four_head_refine:
            assert split_merge and (not cache.TILED_INDEX or tiled_scan)
            cache_options.append(("FOUR_HEAD_REFINE", "1"))
        if fast_refine:
            cache_options.append(("FAST_REFINE", "1"))
    if probe is not None:
        row, trace = probe
        assert 0 <= row < tokens and trace.shape[-1] == 128
        cache_options.append(("PROBE_INDEX", str(row)))
    if split_suffix:
        assert split_direct and compact and own_queries
        if small_suffix:
            assert queries == 2 and not direct
        elif short_direct:
            assert queries == 4
            assert parallel_select and tokens == 384 and n == 96 and shards == 4
        else:
            assert direct and tokens == 512 and n == 64 and queries == 4 and shards == 2
        assert not (multicast_index or paired or peer_index or burst or tagged_index or split_index)
        cache_options.append(("SPLIT_SUFFIX", "1"))
    if repeat_exit:
        cache_options.append(("REPEAT_EXIT", "1"))
    if implicit_first:
        assert split_suffix and not (adaptive_compact or paired_counts or share_cutoff or fast_tail)
        assert not (max_scores or preload_scores)
        cache_options.append(("IMPLICIT_FIRST", "1"))
    if short_direct:
        assert own_queries and ((queries == 2 and shards in (2, 4)) or queries == shards == 4) and not direct
        cache_options.extend([("SHORT_DIRECT", "1"), ("DIRECT_MERGE", "1")])
    if direct:
        assert own_queries and queries == 4 and shards == 2
        cache_options.append(("DIRECT_MERGE", "1"))
    if burst:
        assert own_queries
        cache_options.append(("INDEX_BURST", "1"))
    if peer_index:
        assert not (paired or burst or tagged_index) and own_queries
        assert n % (2 * shards) == 0 and (split_direct or (split_index and prefetch_index))
        cache_options.append(("PEER_INDEX", "1"))
    if tagged_index:
        assert not burst and not paired
        cache_options.append(("TAGGED_INDEX", "1"))
    if lookahead or tagged_index:
        assert (split_direct or (split_index and prefetch_index)) and own_queries
        cache_options.append(("INDEX_LOOKAHEAD", "1"))
    if paired:
        assert not cache.TILED_INDEX, "Paired scoring uses a separate tilization buffer"
        assert n // shards * cluster >= tokens
        cache_options.append(("PAIRED_SCORES", "1"))
    if full_stripe:
        assert not (prune or compact)
        cache_options.append(("FULL_STRIPE", "1"))
    if expand_compact:
        cache_options.append(("EXPAND_COMPACT", "1"))
    if resident_compact:
        assert own_queries and split_kv and kv.shape[-1] == 272
        assert queries == 8 and shards == 6 and n == 96 and tokens == 512
        assert pt_bytes >= 32768 and block_size % 32 == 0 and not (local_kv or local_index)
        cache_options.append(("RESIDENT_COMPACT", "1"))
    if sfpu_keys:
        assert interleave_rows and short_direct and queries == shards == 4
        assert not (paired or max_scores or screen_rows or half_index) and probe is None
        cache_options.append(("SFPU_KEYS", "1"))
    if interleave_rows:
        assert block_size % 32 == 0 and not cache.TILED_INDEX
        assert (short_direct and split_direct and queries == shards == 4) or (
            early_direct and split_index and queries == 8 and shards == 6
        )
        cache_options.append(("INTERLEAVE_ROWS", "1"))
    if third_direct:
        assert early_direct and split_index and queries == 8 and shards == 6 and n == 96 and tokens == 512
        assert not (burst or tagged_index or peer_index)
        cache_options.append(("THIRD_DIRECT", "1"))
    if early_direct:
        assert canonical
        cache_options.append(("EARLY_NATIVE", "1"))
        if queries == 8:
            assert own_queries and split_merge and prefetch_index and shards in (4, 6)
            assert not (short_direct or direct or split_direct or probe)
            cache_options.extend([("EARLY_DIRECT", "1"), ("DIRECT_MERGE", "1"), ("SPLIT_DIRECT", "1")])
    if ordered_bits:
        assert canonical
        cache_options.append(("ORDERED_BITS", "1"))
    if canonical:
        # High digit counts use the score buffer after the temporary IDs.
        scratch_words = (32 if ordered_bits and split_merge else 64) * 1024
        assert table.shape[-1] * block_size <= (scratch_words - 2048) * 1024
        cache_options.append(("CANONICAL_ORDER", "1"))
    if prune or compact:
        cache_options.append(("PRUNE_INDEX", "1"))
    if screen_rows:
        assert split_index and queries == 8
        max_scores = True
        cache_options.append(("SCREEN_ROWS", "1"))
    if max_scores:
        assert compact and (not paired or multicast_index)
        cache_options.append(("MAX_SCORES", "1"))
    if preload_scores:
        assert compact
        cache_options.append(("PRELOAD_SCORES", "1"))
    if compact:
        cache_options.append(("COMPACT_INDEX", "1"))
    if metadata is not None:
        cache_options.append(("DYNAMIC_ROWS", "1"))
    ct = [
        tokens,
        n,
        stripe,
        pos.shape[-1] * 4,
        pt_bytes,
        block_size,
        int(timing is not None),
        int(params is not None),
        queries,
        ranks,
        shards,
    ]
    for a in tensors:
        ct.extend(ttnn.TensorAccessorArgs(a).get_compile_time_args())

    record = record_keys if row_offset == 3584 else None
    if record is not None:
        assert tokens == 512 and params is not None and ik_cache.dtype == ttnn.bfloat16
        assert (
            ttnn.TensorAccessorArgs(record).get_compile_time_args()
            == ttnn.TensorAccessorArgs(ik_cache).get_compile_time_args()
        )

    def kernel(name, args, config, grid=cores, extra=()):
        defines = cache_options + list(extra)
        if carry_kv and name == "read.cpp":
            defines.append(("NEMO_CARRY_KV", "1"))
        compile_args = ct
        # In window zero the relay releases W1 but has no preceding
        # attention result for W2. Leave both feeder kernels unchanged.
        if tail_six and (name == "multicast.cpp" or has_down and name in ("multicast_tilize.cpp", "shared_fetch.cpp")):
            defines.append(("DSA_TAIL_SIX", str(tail_six)))
            if has_down and name == "multicast.cpp":
                assert overlay.mixed_args == list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
                defines.append(("DSA_OUT_ARGS", str(len(ct))))
                compile_args = [*ct, *overlay.wide_args]
        if resident_four and name in ("read.cpp", "write.cpp", "compute.cpp"):
            defines.append(("NEMO_RESIDENT_FOUR", "1"))
            if resident_early:
                defines.append(("NEMO_RESIDENT_EARLY", "1"))
        if twin_score and name in ("read.cpp", "write.cpp", "compute.cpp"):
            defines.append(("NEMO_TWIN_SCORE", "1"))
        if twin_pack and name == "compute.cpp":
            defines.append(("NEMO_TWIN_PACK", "1"))
        if (chain_relay or short_chain) and name in ("read.cpp", "multicast.cpp"):
            defines.append(("NEMO_CHAIN_RELAY", str(chain_slots)))
        if relay_depth != 1 and name in ("read.cpp", "multicast.cpp"):
            defines.append(("NEMO_RELAY_DEPTH", str(relay_depth)))
            if relay_workspace is not None:
                defines.append(("NEMO_RELAY_WORKSPACE", "1"))
        if score_ahead and name == "read.cpp":
            defines.append(("NEMO_SCORE_AHEAD", str(score_ahead)))
        if quick_pull and name == "read.cpp":
            defines.append(("NEMO_QUICK_PULL", "1"))
        if split_feed and name in ("multicast.cpp", "shared_fetch.cpp", "multicast_tilize.cpp"):
            defines.append(("NEMO_SPLIT_FEED", "1"))
        if feed_ahead and name == "shared_fetch.cpp":
            defines.append(("NEMO_FEED_AHEAD", "1"))
        if short_packet and name in ("read.cpp", "write.cpp", "compute.cpp"):
            defines.append(("NEMO_SHORT_PACKET", "1"))
        if fold_mask and name == "compute.cpp":
            defines.append(("NEMO_FOLD_MASK", "1"))
        if pack_blend and name == "compute.cpp":
            defines.append(("NEMO_PACK_BLEND", "1"))
        if retained_pairs and name == "compute.cpp":
            defines.append(("RETAINED_PAIRS", "1"))
        if sparse_table and name == "read.cpp":
            defines.append(("NEMO_SPARSE_TABLE", "1"))
        if tail_order and name in ("read.cpp", "write.cpp"):
            defines.append(("NEMO_TAIL_ORDER", "1"))
        if source_order and name in ("read.cpp", "write.cpp"):
            defines.append(("NEMO_SOURCE_ORDER", "1"))
        if direct_rank and name in ("read.cpp", "write.cpp"):
            defines.append(("NEMO_DIRECT_RANK", "1"))
        if fused_window and name in ("read.cpp", "write.cpp"):
            defines.append(("NEMO_FUSED_WINDOW", "1"))
        if mask_pairs and name in ("read.cpp", "write.cpp"):
            defines.append(("MASK_PAIRS", "1"))
            if pilot_pool and name == "read.cpp":
                defines.append(("NEMO_PILOT_POOL", "1"))
            if pilot_lanes:
                defines.append(("NEMO_PILOT_LANES", "1"))
            if band_cutoff:
                defines.append(("NEMO_BAND_CUTOFF", "1"))
            if resident_append:
                defines.append(("NEMO_RESIDENT_APPEND", "1"))
            if resident_bins:
                defines.append(("NEMO_RESIDENT_BINS", "1"))
            if idle_bins:
                defines.append(("NEMO_IDLE_BINS", "1"))
            if hit_path:
                defines.append(("NEMO_HIT_PATH", "1"))
        if pilot_tiles and name in ("read.cpp", "compute.cpp"):
            defines.append(("NEMO_PILOT_TILES", "1"))
        if (pilot_pair or pilot_tiles) and name == "compute.cpp":
            defines.append(("NEMO_PILOT_PAIR", "1"))
        if relay_prefetch and name == "read.cpp":
            defines.append(("RELAY_PREFETCH", "1"))
        if record is not None and name == "read.cpp":
            defines.append(("NEMO_RECORD_KEYS", str(record.buffer_address())))
        if name == "multicast.cpp":
            if gate_peers:
                defines.append(("DSA_GATE_SIX", "12"))
            if pipeline_ready:
                defines.append(("PIPELINE_READY", "1"))
            if shared_tiles:
                defines.append(("MULTICAST_TILES", "1"))
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / name),
            defines=defines,
            core_ranges=grid,
            compile_time_args=compile_args,
            runtime_args=args,
            config=config,
        )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        bfp8_pack_precise=kv.shape[-1] == 272,
    )

    gate_peers = []
    if overlay is not None:
        assert relay_ring and peer_signals and dual_sender and kv.shape[-1] == 512
        assert tokens == 512 and queries == 8 and shards == 6 and n == 96
        extra_kernels, extra_cbs, extra_tensors = overlay.fragment(shared)
        cbs.extend(extra_cbs)
        if overlay.entry:
            assert overlay.gate
            joined = staging.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in overlay.spare]))
            sems[11] = ttnn.SemaphoreDescriptor(11, ttnn.CoreType.WORKER, joined, 0)
        if overlay.exit:
            assert own_queries and exchange and overlay.gate
            receive, buffers, work = overlay.receiver(exchange, cfg)
            extra_kernels.extend(receive)
            cbs.extend(buffers)
            extra_tensors.extend(work)
        if overlay.gate:
            assert not (relay_pilot or dual_ring) and len(loaders) == len(overlay.spare) == shards
            assert len(sems) == 13 and multicast_index and shared_tiles
            # The relay's REGISTER address is also valid on the disjoint
            # projection workers, where slot 12 is a single ready bit.
            gate_grid = staging.merge(ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in overlay.spare]))
            sems[12] = ttnn.SemaphoreDescriptor(12, ttnn.CoreType.WORKER, gate_grid, 0)
            gate_peers = [(c.x << 16) | c.y for c in map(mesh.worker_core_from_logical_core, overlay.spare)]

    if resident_four:
        assert len(sems) == 13
        sems.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (13, 14))

    if balance_readers:
        # Bit g selects NoC1 for the reader in query group g. Minimize
        # estimated busiest-link traffic from the 16-way relay pulls,
        # including loader ingress and publication, on a 17x12 torus.
        # Each shard sends one copy of every key to its relay, then
        # the 16 readers pull one page each from all 16 relay slots.
        reader_masks = (0xAAC4, 0x2D13, 0x6CCA, 0xA515, 0x1B6E, 0x461B)
        directions = {(c.x, c.y): (reader_masks[i % shards] >> (i // shards)) & 1 for i, c in enumerate(workers)}
        assert len(directions) == n

    def network(core):
        if chain_relay or short_chain or balance_readers:
            return directions[core.x, core.y]
        return int((core.x + core.y) % 3 != 0)

    def build(rank):
        # Runtime args are indexed over each kernel's own bounding box.
        # A partial worker row can leave one NoC group narrower than the other.
        rt = [ttnn.RuntimeArgs(), ttnn.RuntimeArgs()]
        cr = ttnn.RuntimeArgs()
        for i, c in enumerate(workers):
            rt[network(c)][c.x][c.y] = [
                i,
                *(a.buffer_address() for a in tensors),
                selected.buffer_address() if selected is not None else 0,
                timing.buffer_address() if timing is not None else 0,
                *peers,
                params.buffer_address() if params is not None else 0,
                rank,
                exchange.sender_xy(i) if exchange else 0,
                row_offset,
                *([helpers_xy[i] if i < len(helpers_xy) else 0] if spare_kv else []),
                *([sources[i]] if multicast_index else []),
                *(stripe_xy if striped_tail and not relay_ring else []),
                *([trace.buffer_address()] if probe is not None else []),
            ]
            cr[c.x][c.y] = [i, rank]
        kernels = [kernel("compute.cpp", cr, cfg)]
        for group in (0, 1):
            active = [c for c in workers if network(c) == group]
            if not active:
                continue
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in active])
            nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
            read, write = nocs[group], nocs[1 - group]
            dm = ttnn.DataMovementConfigDescriptor
            kernels.extend(
                [
                    kernel("read.cpp", rt[group], dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=read), grid),
                    kernel("write.cpp", rt[group], dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=write), grid),
                ]
            )
        if spare_kv:
            aux = ttnn.RuntimeArgs()
            for i, c in enumerate(helpers):
                aux[c.x][c.y] = [
                    i,
                    pos.buffer_address(),
                    table.buffer_address(),
                    kv.buffer_address(),
                    row_offset,
                    helpers_xy[i],
                    *peers,
                ]
            kernels.append(kernel("spare_kv.cpp", aux, ttnn.ReaderConfigDescriptor(), helper_grid))
        if multicast_index:
            # Keep each loader on NCRISC. A second group of eight
            # readers for a shard uses the opposite NoC to the first.
            indexed = list(enumerate(loaders))
            streams = [(0, ttnn.ReaderConfigDescriptor(), indexed)]
            if split_loaders or ring_pairs:
                streams = []
                for lane, noc in enumerate((ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)):
                    assignment = [(j, c) for j, c in indexed if (j % shards + j // shards) % 2 == lane]
                    config = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=noc)
                    streams.append((0, config, assignment))
            elif multicast_quarters:
                streams.append((1, ttnn.WriterConfigDescriptor(), indexed))
            covered = [j + channel * len(loaders) for channel, _, group in streams for j, _ in group]
            assert sorted(covered) == list(range(len(destinations)))
            for channel, config, group in streams:
                active_loaders = loader_cores
                if split_loaders or ring_pairs:
                    active_loaders = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for _, c in group])
                loader_rt = ttnn.RuntimeArgs()
                for j, c in group:
                    packets = destinations[j + len(loaders) * channel]
                    if peer_signals:
                        assert channel == 0
                        packets = peer_packets(packets, peers[j::shards])
                    loader_rt[c.x][c.y] = [
                        channel * shards + j % shards,
                        pos.buffer_address(),
                        table.buffer_address(),
                        ik_cache.buffer_address(),
                        row_offset,
                        len(packets),
                        *(v for packet in packets for v in packet),
                        *(peers[j::shards] if relay_ring else []),
                        *([gate_peers[j]] if gate_peers else []),
                        *(overlay.loader_args[j] if has_down else []),
                    ]
                if shared_tiles:
                    # Each feeder uses the NoC opposite its multicast
                    # writer. Spread the larger packets over both NoCs.
                    dm = ttnn.DataMovementConfigDescriptor
                    lane = group[0][0] % 2 if ring_pairs else 0
                    nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
                    feeder = dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[1 - lane])
                    if dual_ring:
                        odd = (("RING_SECOND", "1"),)
                        kernels.append(kernel("multicast.cpp", loader_rt, feeder, active_loaders, extra=odd))
                    else:
                        kernels.append(kernel("shared_fetch.cpp", loader_rt, feeder, active_loaders))
                    kernels.append(kernel("multicast_tilize.cpp", loader_rt, cfg, active_loaders))
                    config = dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[lane])
                elif multicast_tiles:
                    kernels.append(kernel("multicast_tilize.cpp", loader_rt, cfg, loader_cores))
                    config = ttnn.WriterConfigDescriptor()
                kernels.append(kernel("multicast.cpp", loader_rt, config, active_loaders))
            if striped_tail and not relay_ring:
                stripe_rt = ttnn.RuntimeArgs()
                for port, c in enumerate(striped):
                    stripe_rt[c.x][c.y] = [
                        port,
                        pos.buffer_address(),
                        table.buffer_address(),
                        ik_cache.buffer_address(),
                        row_offset,
                        *peers[5::6],
                    ]
                pages = [("STRIPED_PAGES", "1")]
                kernels.append(kernel("multicast_tilize.cpp", stripe_rt, cfg, stripe_cores, pages))
                kernels.append(kernel("striped_loader.cpp", stripe_rt, ttnn.WriterConfigDescriptor(), stripe_cores))
        if overlay is not None:
            kernels.extend(extra_kernels)
        return ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    program = exchange.program(ct, build, projected if own_queries else None, dense_groups) if exchange else build(0)
    if probe is not None:
        tensors.insert(-1, trace)
    if selected is not None:
        tensors.insert(-1, selected)
    if timing is not None:
        tensors.insert(-1, timing)
    if params is not None:
        tensors.insert(-1, params)
    if record is not None:
        tensors.insert(-1, record)

    if overlay is not None:
        tensors[-1:-1] = extra_tensors
    if relay_workspace is not None:
        tensors.insert(-1, relay_workspace)
    if direct_workspace is not None:
        tensors.insert(-1, direct_workspace)
    if kv_workspace is not None:
        tensors.insert(-1, kv_workspace)

    def run(keepalive=exchange):
        # Hold the global entry semaphore across repeated calls.
        return ttnn.generic_op(tensors, program)

    return run

# SPDX-License-Identifier: Apache-2.0
"""Device-only tests invoked through the parent model's committed job runner."""

import argparse
import glob
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...dispatch import DEFAULT_RING_KIB, worker_l1_size
from .. import cache as kv_format
from ..check import cache_rows, compare, extend, pack_cache, projections, unpack_rows
from . import bind


def expand_recorded_kv(packed, projected, prefix):
    """Replay identical numerical K/V values using ordinary BF16 cache rows."""
    assert all(torch.equal(pack_cache(rank[:, 1024:1536]), packed[prefix // 2 :]) for rank in projected)
    rows = torch.empty((2 * len(packed), 512), dtype=torch.bfloat16)
    for i, chunk in enumerate(packed.split(8192)):
        expanded = unpack_rows(cache_rows(chunk)).bfloat16()
        assert torch.equal(pack_cache(expanded), chunk)
        rows[i * 16384 : (i + 1) * 16384] = expanded
    return rows


def report_scan(events, full, relay_ring=False):
    """Per-worker costs in microseconds per input token across a 512-row dispatch."""
    tables = events.reshape(-1, 96, 64).long()
    active = tables[:, :, 20] > 0
    if full:
        assert active.all()
    ids = torch.arange(1, 97).expand_as(active)
    assert (tables[:, :, 20][active] == ids[active]).all()
    values = tables[active]
    if not len(values):
        return
    assert (values >= 0).all()
    # Direct reads include a few score pages still in flight at the
    # switch. For short cases with no common interval, all reads are direct.
    total = values[:, 15]
    direct = torch.where(values[:, 12] > 0, values[:, 12], total)
    detached = values[:, 14] > 0
    print("mesh scan workers", len(values), "detached", int(detached.sum()))

    def show(label, counts):
        costs = counts.float() / (512 * 1350)
        slow = int(values[:, 21].argmax())
        points = (costs.median(dim=0).values, costs.max(dim=0).values, costs[slow])
        print(label, "us/token (median, max, last scan)", *[[round(float(v), 3) for v in p] for p in points])

    show(
        "direct, shared tail, wait after detach, scan total, BRISC select, NCRISC select, through merge",
        torch.stack(
            [direct, total - direct, values[:, 19], values[:, 21], values[:, 22], values[:, 16], values[:, 23]], 1
        ),
    )
    before = torch.where((values[:, 12] > 0)[:, None], values[:, :6], values[:, 6:12])
    for label, columns in (("direct", before), ("tail", values[:, 6:12] - before)):
        show(label + " reserve, issue, barrier, wait, consume, cutoff", columns)
    # Physical workers are enumerated in query groups of six. Track
    # the slowest worker on each logical shard, including nonowners.
    by_shard = []
    for shard in range(6):
        part = values[(values[:, 20] - 1) % 6 == shard]
        if not len(part):
            by_shard.append([])
            continue
        last = part[part[:, 21].argmax()]
        costs = last[[21, 7, 8, 9, 10, 11]].float() / (512 * 1350)
        by_shard.append([round(float(v), 3) for v in costs])
    print("last worker on shards 0–5, scan, issue, barrier, wait, consume, cutoff us/token", by_shard)
    if relay_ring:
        show("page table, cache setup through barrier", values[:, 30:32])
    ring = values[:, 24:30]
    if (ring[:, 0] > 0).any():
        per_shard = []
        for shard in range(6 if relay_ring else 5):
            rows = ring[((values[:, 20] - 1) % 6 == shard) & (ring[:, 0] > 0)]
            if not len(rows):
                per_shard.append([])
                continue
            costs = rows[:, 1:].float().mean(dim=0) / (512 * 1350)
            per_shard.append([int(rows[0, 0]), *(round(float(v), 3) for v in costs)])
        print("ring groups, feeder, credit, broadcast, signal, table restore us/token", per_shard)
    # The striped shard has no multicast profile. Its two movers
    # can instead record how far they advanced past each checkpoint.
    deferred = values[(values[:, 20] - 1) % 6 == 5, 25:31]
    if not relay_ring and len(deferred) and (deferred > 0).any():
        print("extra keys before cutoff on shard five, BRISC and NCRISC", deferred.float().mean(dim=0).tolist())
    checkpoints = values[:, 32:].reshape(-1, 2, 4, 4)
    for half, counters in zip(("BRISC", "NCRISC"), checkpoints.unbind(1), strict=True):
        show(half + " histogram, sync, quantile, sync", counters.sum(dim=1))
        show(half + " checkpoint 1-4", counters.sum(dim=2))


def report_terminal_rank(records):
    buckets = [0] * 6
    rows = []
    for rank, table in enumerate(records.long().tolist()):
        for query in range(0, 512, 2):
            if query // 8 % 4 != rank:
                continue
            timing, trace = table[query : query + 2]
            assert timing[1] == 2 and trace[1] == trace[9] == 0
            for half in (0, 1):
                count, _, tail, flags, dma, ranked, repaired, finish = trace[half * 8 : (half + 1) * 8]
                status = flags & 15
                assert 1 <= status <= 5 and 0 <= tail <= 4096 and tail <= count <= 14336
                buckets[status] += 1
                phases = [dma, ranked - dma, max(0, repaired - ranked), max(0, finish - repaired)]
                # Column 4 includes the peer gather barrier and the worker's final publication.
                rows.append(
                    (timing[4], max(dma, ranked, repaired, finish), query + half, status, count, tail, flags, phases)
                )
    assert len(rows) == 512
    print("direct rank rows, size fallback, rank fallback, repair replay, ordered, sorted", buckets[1:])
    for key, desc in [(0, "last merge interval"), (1, "longest direct attempt")]:
        span, _, row, status, count, tail, flags, phases = max(rows, key=lambda x: (x[key], x[1]))
        print(
            desc,
            row,
            "status",
            status,
            "total/tail/near",
            count,
            tail,
            (flags >> 4) & 255,
            "cutoff high",
            hex(flags >> 12),
            "merge us/token",
            round(span / 691200, 4),
            "DMA/rank/refine/emit",
            [round(x / 691200, 4) for x in phases],
        )


def run(
    mesh,
    prefix,
    tokens,
    block,
    data,
    w,
    gold,
    repeats,
    profile,
    workers,
    queries,
    fabric,
    compressed,
    pad_to,
    shards,
    prune,
    compact,
    own_queries,
    ties,
    check_baseline,
    canonical,
    ordered_bits,
    early_direct,
    third_direct,
    tiled_scan,
    early_stream,
    interleave_rows,
    sfpu_keys,
    fast_refine,
    four_head_refine,
    local_refine,
    paired,
    burst,
    lookahead,
    tagged_index,
    peer_index,
    max_scores,
    preload_scores,
    full_stripe,
    direct,
    dump_row,
    refine,
    split_index,
    share_cutoff,
    fine_cutoff,
    trim_merge,
    split_merge,
    dense_groups,
    block_qk,
    split_kv,
    kv_pairs,
    split_direct,
    split_suffix,
    implicit_first,
    repeat_exit,
    short_direct,
    prefetch_index,
    scan_profile,
    scan_epochs,
    multicast_index,
    multicast_quarters,
    align_cutoff,
    global_cutoff,
    sample_threshold,
    pilot_histogram,
    pilot_carry,
    pilot_tail,
    fast_cutoff,
    lane_cutoff,
    fifth_cutoff,
    spaced_cutoff,
    adaptive_compact,
    paired_counts,
    parallel_select,
    dual_sender,
    fast_scatter,
    four_scatter,
    zero_scatter,
    four_consume,
    wide_direct,
    share_short,
    local_kv,
    spare_kv,
    pipe_kv,
    row_exp,
    local_index,
    kv_slots,
    fast_tiles,
    fast_compact,
    half_index,
    half_attention,
    row_max,
    screen_bands,
    blend_and_screen,
    screen_octets,
    fast_tail,
    adaptive_final,
    multicast_halves,
    split_loaders,
    four_slots,
    consume_multicast,
    overlap_loader,
    striped_tail,
    shared_tiles,
    share_startup,
    ring_pairs,
    defer_tail,
    pair_stream,
    flow_ring,
    dual_ring,
    relay_ring,
    peer_signals,
    twin_score,
    twin_pack,
    quick_pull,
    chain_relay,
    short_chain,
    resident_four,
    relay_depth,
    score_ahead,
    short_packet,
    feed_ahead,
    split_feed,
    pack_blend,
    fold_mask,
    relay_prefetch,
    pilot_burst,
    pilot_pair,
    relay_pilot,
    mask_pairs,
    hit_path,
    idle_bins,
    pilot_lanes,
    pilot_pool,
    band_cutoff,
    sparse_table,
    team_refine,
    rank_window,
    fused_window,
    source_order,
    direct_rank,
    pair_digits,
    retained_pairs,
    window_stream,
    pilot_bins,
    handoff_tail,
    balance_tail,
    relay_skew,
    local_pilot,
    aligned_loaders,
    isolated_loaders,
    key_masks,
    pipeline_ready,
    multicast_tiles,
    multicast_after,
    detach_at,
    check_transport,
    screen_rows,
    regions,
    replay,
    decode_workspace=False,
    pilot_tiles=False,
    balance_readers=False,
    resident_early=False,
    dense_pages=False,
    resident_bins=False,
    hold_kv=False,
    tail_order=False,
    quick_local=False,
    resident_append=False,
):
    q, kv, iq, ik, mix = data
    if dump_row is not None and refine is None:
        refine = False
    if ties:
        mix = torch.zeros_like(mix)
    end = prefix + tokens
    if replay is None:
        kv = extend(kv, end)
        ik = extend(ik, end)
    live = torch.arange(prefix, end)
    sample = live % len(q)
    if regions is not None:
        assert prefix >= 2048
        for j, source in enumerate(regions):
            lo, hi = prefix * j // 6, prefix * (j + 1) // 6
            ik[lo:hi] = extend(source, hi - lo)
    if replay is not None:
        assert prefix >= 2048 and check_transport and prefix % block == tokens % block == 0
        native = replay.get("native_bf16", False)
        if native:
            from ...recorded import normalized_projection, verify_native

            assert not compressed and not replay["expand_kv"]
            normalized = normalized_projection(replay["projected"], replay["normalized_keys"])
            # Verify all 512 captured rows before extracting a shorter
            # interval. Keep the prefix, keys and K/V in absolute order.
            trim = 128 if tokens == 384 else 0
            assert prefix == replay["prefix"] + trim
            verify_native(replay["kv"], replay["keys"], normalized, prefix - trim)
            if trim:
                replay = {
                    **replay,
                    "iq": replay["iq"][trim:],
                    "mix": replay["mix"][trim:],
                    "projected": replay["projected"][:, trim:],
                    "mixed": replay["mixed"][:, trim:],
                }
        else:
            assert compressed != replay["expand_kv"]
            assert replay["kv"].shape == (end // 2, 272) and replay["kv"].dtype == torch.int32
        ik = replay["keys"].reshape(end, 128).bfloat16()
        iq = replay["iq"].reshape(tokens, 4, 128).float()
        mix = replay["mix"].reshape(tokens, 4).float()
        projected = replay["projected"].reshape(4, tokens, 2304).bfloat16().contiguous()
        assert torch.equal(projected[0, :, 1536:2048], iq.flatten(1))
        assert torch.equal(projected[0, :, 2240:2244], mix)
        q = projected[:, :, :1024].transpose(0, 1).reshape(tokens, 16, 256).float()
        sample = torch.arange(tokens)
        if native:
            kv = replay["kv"]
        elif not compressed:
            kv = expand_recorded_kv(replay["kv"], projected, prefix)
            projected = projected.clone()
            projected[:, :, 1024:1536] = kv[prefix:]
            print("replayed packed values in a BF16 cache with matching live K/V")
        print("replay prefix", prefix, "tokens", tokens, "block", block)
    else:
        print("prefix", prefix, "tokens", tokens, "block", block, "synthetic after", len(q))
        host = torch.cat(
            [
                q[sample].reshape(tokens, 4, 1024),
                torch.cat(
                    [kv[live], F.pad(iq[sample].flatten(1), (0, 64)), ik[live], F.pad(mix[sample], (0, 60))], dim=1
                )[:, None, :].expand(-1, 4, -1),
            ],
            -1,
        )
    capacity = pad_to or tokens
    assert capacity >= tokens
    if replay is not None:
        assert capacity == tokens
        host = projected.view(-1, 2304)
    else:
        host = F.pad(host, (0, 0, 0, 0, 0, capacity - tokens), value=torch.nan)
        host = host.transpose(0, 1).reshape(4 * capacity, 2304).contiguous().bfloat16()
    n = -(-end // block)
    permutation = torch.randperm(n)
    slots = (permutation[:, None] * block + torch.arange(block)).flatten()
    pos = torch.zeros(1, 32, dtype=torch.int32)
    pos[0, 0] = prefix
    pos[0, 2] = tokens
    replay_width = 4224 if replay is not None and native and tokens == 384 else 32768
    table = F.pad(permutation, (0, replay_width - n if replay is not None else -n % 16)).int()[None]
    if replay is None or not compressed:
        cache = torch.full((n * block, 512), torch.nan, dtype=torch.bfloat16)
        cache[slots[:prefix]] = kv[:prefix].bfloat16()
    else:
        cache = torch.zeros_like(replay["kv"])
        cache[slots[:prefix:2] // 2] = replay["kv"][: prefix // 2]
    keys = torch.full((n * block, 128), torch.nan, dtype=torch.bfloat16)
    keys[slots[:prefix]] = ik[:prefix].bfloat16()

    def upload(x, shard=False):
        host = ttnn.from_torch(
            x,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16 if x.dtype == torch.bfloat16 else ttnn.int32,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh),
        )

        return ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    params = None
    if replay is not None:
        norm = [
            w(f"indexer.{key}.{part}").repeat(n)
            for key, n in (("q_input_norm", 1), ("k_norm", 24))
            for part in ("weight", "bias")
        ]
        params = upload(torch.stack(norm).bfloat16())
    inputs = upload(host, True)
    out = upload(torch.full((capacity, 1024), torch.nan, dtype=torch.bfloat16))
    state = [
        upload(x)
        for x in (pos, table, pack_cache(cache) if compressed and replay is None else cache, kv_format.pack_index(keys))
    ]
    selected = upload(torch.full((capacity, 2048), -1, dtype=torch.int32))
    timing_rows = capacity + 4 * 96 if scan_epochs else capacity
    timing = upload(torch.zeros(timing_rows, 16, dtype=torch.int32)) if profile else None
    probe = None
    if dump_row is not None:
        assert 0 <= dump_row < tokens and prefix + dump_row >= 2048
        probe = (dump_row, upload(torch.zeros((end + 31) // 32, 128, dtype=torch.int32)))
    options = dict(
        params=params,
        worker_limit=workers,
        queries=queries,
        fabric=fabric,
        shards=shards,
        prune=prune,
        compact=compact,
        own_queries=own_queries,
        ordered_bits=ordered_bits,
        fast_refine=fast_refine,
        four_head_refine=four_head_refine,
        early_direct=early_direct,
        paired=paired,
        burst=burst,
        lookahead=lookahead,
        tagged_index=tagged_index,
        peer_index=peer_index,
        max_scores=max_scores,
        preload_scores=preload_scores,
        full_stripe=full_stripe,
        direct=direct,
        probe=probe,
        split_index=split_index,
        share_cutoff=share_cutoff,
        fine_cutoff=fine_cutoff,
        trim_merge=trim_merge,
        split_merge=split_merge,
        dense_groups=dense_groups,
        block_qk=block_qk,
        split_kv=split_kv,
        kv_pairs=kv_pairs,
        split_direct=split_direct,
        short_direct=short_direct,
        prefetch_index=prefetch_index,
        refine=refine,
        canonical=canonical,
        metadata=state[0] if pad_to else None,
    )
    relay_workspace = None
    if decode_workspace:
        from ...moe.ahead import workspace

        relay_workspace = workspace(mesh)
    direct_workspace = None
    if wide_direct:
        from ...moe.ahead import workspace

        direct_workspace = workspace(mesh)
    kv_workspace = None
    if hold_kv:
        from ...moe.ahead import workspace

        kv_workspace = workspace(mesh)
    op = bind(
        mesh,
        inputs,
        out,
        *state,
        block,
        selected=selected,
        timing=timing,
        scan_profile=scan_profile,
        scan_epochs=scan_epochs,
        local_refine=local_refine,
        multicast_index=multicast_index,
        multicast_quarters=multicast_quarters,
        align_cutoff=align_cutoff,
        global_cutoff=global_cutoff,
        third_direct=third_direct,
        tiled_scan=tiled_scan,
        early_stream=early_stream,
        interleave_rows=interleave_rows,
        sfpu_keys=sfpu_keys,
        sample_threshold=sample_threshold,
        pilot_histogram=pilot_histogram,
        pilot_carry=pilot_carry,
        pilot_tail=pilot_tail,
        fast_cutoff=fast_cutoff,
        lane_cutoff=lane_cutoff,
        fifth_cutoff=fifth_cutoff,
        spaced_cutoff=spaced_cutoff,
        adaptive_compact=adaptive_compact,
        paired_counts=paired_counts,
        parallel_select=parallel_select,
        split_suffix=split_suffix,
        implicit_first=implicit_first,
        repeat_exit=repeat_exit,
        dual_sender=dual_sender,
        fast_scatter=fast_scatter,
        four_scatter=four_scatter,
        zero_scatter=zero_scatter,
        four_consume=four_consume,
        direct_workspace=direct_workspace,
        share_short=share_short,
        local_kv=local_kv,
        spare_kv=spare_kv,
        pipe_kv=pipe_kv,
        quick_local=quick_local,
        row_exp=row_exp,
        dense_pages=dense_pages,
        kv_workspace=kv_workspace,
        local_index=local_index,
        kv_slots=kv_slots,
        fast_tiles=fast_tiles,
        fast_compact=fast_compact,
        half_index=half_index,
        half_attention=half_attention,
        row_max=row_max,
        screen_bands=screen_bands,
        blend_and_screen=blend_and_screen,
        screen_octets=screen_octets,
        fast_tail=fast_tail,
        adaptive_final=adaptive_final,
        multicast_halves=multicast_halves,
        split_loaders=split_loaders,
        four_slots=four_slots,
        consume_multicast=consume_multicast,
        overlap_loader=overlap_loader,
        striped_tail=striped_tail,
        shared_tiles=shared_tiles,
        share_startup=share_startup,
        ring_pairs=ring_pairs,
        defer_tail=defer_tail,
        pair_stream=pair_stream,
        flow_ring=flow_ring,
        dual_ring=dual_ring,
        relay_ring=relay_ring,
        peer_signals=peer_signals,
        twin_score=twin_score,
        twin_pack=twin_pack,
        quick_pull=quick_pull,
        chain_relay=chain_relay,
        short_chain=short_chain,
        resident_four=resident_four,
        resident_early=resident_early,
        resident_bins=resident_bins,
        resident_append=resident_append,
        tail_order=tail_order,
        relay_depth=relay_depth,
        relay_workspace=relay_workspace,
        score_ahead=score_ahead,
        short_packet=short_packet,
        feed_ahead=feed_ahead,
        split_feed=split_feed,
        balance_readers=balance_readers,
        pack_blend=pack_blend,
        fold_mask=fold_mask,
        relay_prefetch=relay_prefetch,
        pilot_burst=pilot_burst,
        pilot_pair=pilot_pair,
        relay_pilot=relay_pilot,
        mask_pairs=mask_pairs,
        hit_path=hit_path,
        idle_bins=idle_bins,
        pilot_lanes=pilot_lanes,
        pilot_pool=pilot_pool,
        pilot_tiles=pilot_tiles,
        band_cutoff=band_cutoff,
        sparse_table=sparse_table,
        team_refine=team_refine,
        rank_window=rank_window,
        fused_window=fused_window,
        source_order=source_order,
        direct_rank=direct_rank,
        pair_digits=pair_digits,
        retained_pairs=retained_pairs,
        window_stream=window_stream,
        pilot_bins=pilot_bins,
        handoff_tail=handoff_tail,
        balance_tail=balance_tail,
        relay_skew=relay_skew,
        local_pilot=local_pilot,
        aligned_loaders=aligned_loaders,
        isolated_loaders=isolated_loaders,
        key_masks=key_masks,
        pipeline_ready=pipeline_ready,
        multicast_tiles=multicast_tiles,
        multicast_after=multicast_after,
        detach_at=detach_at,
        screen_rows=screen_rows,
        **options,
    )
    op()

    def read(tensor=out):
        y = torch.cat([ttnn.to_torch(t).float().reshape(capacity, 4, 256) for t in ttnn.get_device_tensors(tensor)], 1)
        assert torch.count_nonzero(y[tokens:]) == 0
        return y[:tokens]

    got = read()
    if replay is not None:
        expected = replay["mixed"].reshape(4, tokens, 4, 256).transpose(0, 1).reshape(tokens, 16, 256)
        assert torch.equal(got.bfloat16().view(torch.int16), expected.bfloat16().view(torch.int16))
        print("all recorded head outputs match")
    if profile:
        counters = ttnn.get_device_tensors(timing)
        if scan_profile and queries == 8 and prefix >= 2048:
            # A fast worker's return timer also includes the wait for
            # later queries. Use the last pre-return worker on the mesh
            # to estimate exposed return time. Entry skew is not removed.
            records = torch.stack([ttnn.to_torch(t) for t in counters])
            if scan_epochs:
                report_scan(records[:, capacity:], full=prefix >= 32768 and tokens == capacity, relay_ring=relay_ring)
            if direct_rank and scan_epochs and tokens == capacity == 512 and prefix >= 262144:
                report_terminal_rank(records[:, :capacity])
            all_workers = records[:, :capacity].reshape(-1, 16).float()
            stats = all_workers[all_workers[:, 1] > 0]
            end = stats[:, 6]
            sent = end - stats[:, 15]
            index = end - stats[:, 5]
            tail = torch.stack([index.max(), sent.max() - index.max(), end.max() - sent.max()]) / 1350
            print("mesh last arrivals, us per window, index / attention / return", tail.tolist())
        data = ttnn.to_torch(counters[0])[:capacity].float()
        data = data[data[:, 1] > 0]
        us = data[:, 2:7] / data[:, 1:2] / 1350
        print("microseconds per core per query. score stream / select / ids / attention / total")
        print("p50", us.median(dim=0).values.tolist(), "max", us.amax(dim=0).tolist())
        if queries == shards == 4 and short_direct and prefix + tokens > 2048 and not scan_profile:
            detail = data[:, 7:11] / data[:, 1:2] / 1350
            print("microseconds per core per query, KV gather / wait for output / unpack / TP return")
            print("short p50", detail.median(dim=0).values.tolist(), "max", detail.amax(dim=0).tolist())
            if split_kv and not compressed:
                breakdown = data[:, 11:16] / data[:, 1:2] / 1350
                issue = "issue including next address group" if pipe_kv else "issue"
                print(f"microseconds per core per query, K credit / V credit / {issue} / barrier / K elapsed")
                print("gather p50", breakdown.median(dim=0).values.tolist(), "max", breakdown.amax(dim=0).tolist())
        if scan_profile:
            if detach_at:
                print("detached row owners", int((data[:, 0] >= 96).sum()), "of", len(data))
            detail = data[:, 7:16] / data[:, 1:2] / 1350
            print("microseconds per core per query, concurrent counters")
            print(
                "key reserve / issue / barrier / NCRISC wait / consume / release / BRISC wait / consume / return"
                if short_direct
                else "key reserve / issue / barrier / score wait / consume / cutoff / refine BRISC / refine NCRISC / return"
            )
            print("p50", detail.median(dim=0).values.tolist(), "max", detail.amax(dim=0).tolist())
    ids = [ttnn.to_torch(t).long() for t in ttnn.get_device_tensors(selected)]
    if own_queries:
        # Only the rank that consumed a row publishes its selected IDs.
        owner = torch.arange(capacity) // queries % 4
        assembled = torch.stack(ids)[owner, torch.arange(capacity)]
        assert all((rank[owner != i] == -1).all() for i, rank in enumerate(ids))
        ids = [assembled]
    else:
        assert all(torch.equal(ids[0], rank) for rank in ids[1:])
    if canonical:
        if early_direct:
            native = ids[0][max(0, 2048 - prefix) : max(0, min(tokens, 32768 - prefix))]
            assert (native.sort(dim=-1).values.diff(dim=-1) > 0).all()
        chronological_start = 32768 if early_direct else 2048
        sparse = ids[0][max(0, chronological_start - prefix) : tokens]
        assert (sparse.diff(dim=-1) > 0).all()
    if replay is None or not compressed:
        cache[slots[live]] = kv[live].bfloat16()
    else:
        cache[slots[prefix::2] // 2] = replay["kv"][prefix // 2 :]
    keys[slots[live]] = ik[live].bfloat16()
    for actual, target in zip(
        state[2:], (pack_cache(cache) if compressed and replay is None else cache, kv_format.pack_index(keys))
    ):
        for t in ttnn.get_device_tensors(actual):
            torch.testing.assert_close(ttnn.to_torch(t), target, rtol=0, atol=0, equal_nan=True)
    print("caches match")
    assert got.isfinite().all()
    checks = sorted(
        set(
            [
                0,
                tokens // 2,
                tokens - 1,
                *[i for i in (1, 2, 31, 32, 220, 255, 256, 511, 512, 2047 - prefix, 2048 - prefix) if 0 <= i < tokens],
            ]
        )
    )
    if dump_row is not None and dump_row not in checks:
        checks.append(dump_row)
    ok = True
    for i in checks:
        p = prefix + i
        row = sample[i]
        context = kv[: p + 1]
        if p >= 2048:
            loc = ids[0][i]
            assert len(loc.unique()) == 2048 and 0 <= loc.min() and loc.max() <= p
            scores = (
                mix[row].bfloat16().float() @ (iq[row].bfloat16().float() @ ik[: p + 1].bfloat16().float().T).relu()
            )
            best = scores.argsort(descending=True, stable=True)[:2048]
            overlap = int(torch.isin(loc, best).sum())
            print("position", p, "index overlap", overlap, "selected head", loc[:5].tolist())
            ok &= overlap >= (2048 if ties else 2044)
            if i == dump_row:
                rank = i // queries % 4 if fabric else 0
                raw = ttnn.to_torch(ttnn.get_device_tensors(probe[1])[rank]).view(torch.float32).reshape(-1, 4, 32)
                if max_scores or screen_rows:
                    tiles = raw[: (p + 32) // 32]
                    summary = tiles[:, 1, :4].amax(1) if screen_octets else tiles[:, 1, [0, 1, 8, 9]].amax(1)
                    if screen_octets:
                        for span in range(4):
                            bound = tiles[:, 0, span::4].amax(1)
                            assert torch.equal(tiles[:, 1, span:16:4], bound[:, None].expand(-1, 4))
                        print("verified eight-key maxima", len(tiles))
                    assert torch.equal(summary, tiles[:, 0].amax(1))
                    if screen_bands:
                        for parity in range(2):
                            bound = tiles[:, 0, parity::2].amax(1)
                            assert torch.equal(tiles[:, 1, parity:16:2], bound[:, None].expand(-1, 8))
                        print("verified even and odd score maxima", len(tiles))
                    if row_max:
                        assert torch.equal(tiles[:, 1, :16], summary[:, None].expand(-1, 16))
                    print("verified score maxima", len(tiles))
                if block % 32 == 0 and not kv_format.TILED_INDEX:
                    packed = (prefix + min(tokens, (i // queries + 1) * queries)) // 32
                    idx = torch.arange(32)
                    raw[:packed] = raw[:packed, :, (idx % 8) * 4 + idx // 8].clone()
                device = raw.permute(1, 0, 2).reshape(4, -1)[:, : p + 1]
                winners = device[0].argsort(descending=True, stable=True)[:2048]
                if not (max_scores or screen_rows):
                    dots = iq[row].bfloat16().float() @ ik[: p + 1].bfloat16().float().T
                    mixed = mix[row].bfloat16().float() @ torch.cat((dots[:1], device[1:])).relu()
                    ref = torch.cat((scores[None], dots[1:]))
                    error = (device - ref).abs()
                    print(
                        "probe raw error median/max",
                        error.median(1).values.tolist(),
                        error.max(1).values.tolist(),
                        "with 3 device heads",
                        (device[0] - mixed).abs().max().item(),
                    )
                print(
                    "probe device sort overlap",
                    int(torch.isin(loc, winners).sum()),
                    "raw samples",
                    device[:, :4].tolist(),
                    scores[:4].tolist() if max_scores or screen_rows else ref[:, :4].tolist(),
                )
                for changed in [best[~torch.isin(best, loc)], loc[~torch.isin(loc, best)]]:
                    print(
                        "changed",
                        changed[:10].tolist(),
                        "device/reference",
                        device[0, changed[:10]].tolist(),
                        scores[changed[:10]].tolist(),
                    )
                assert torch.equal(loc.sort().values, winners.sort().values)
            if replay is not None and not replay.get("native_bf16", False):
                pairs = cache_rows(replay["kv"][best // 2]).reshape(-1, 2, 544)
                context = unpack_rows(pairs[torch.arange(len(best)), best % 2])
            else:
                context = kv[best]
        k, v = context.bfloat16().float().chunk(2, -1)
        expected = ((q[row].bfloat16().float() @ k.T) / 16).softmax(-1) @ v
        ok &= compare(f"position {p} heads", got[i], expected)
        if p < len(q):
            ok &= compare(
                f"position {p} projected", F.linear(got[i].flatten(), w("wo.weight")), gold["attention_output"][p]
            )
    assert ok
    if repeats:
        ttnn.synchronize_device(mesh)
        before = time.perf_counter()
        for _ in range(repeats):
            op()
        ttnn.synchronize_device(mesh)
        dt = (time.perf_counter() - before) / repeats
        print(f"prefill DSA {dt*1e3:.4f} ms, {dt*1e6/tokens:.4f} us/token with index readback enabled")
        torch.testing.assert_close(read(), got, rtol=0, atol=0)
    if check_transport:
        assert (
            local_refine
            or four_head_refine
            or tiled_scan
            or parallel_select
            or split_suffix
            or repeat_exit
            or dual_sender
            or fast_scatter
            or share_short
            or local_kv
            or local_index
            or sfpu_keys
            or fast_tiles
            or fast_compact
            or half_index
            or half_attention
            or multicast_index
            or multicast_quarters
            or multicast_halves
            or multicast_tiles
            or multicast_after
            or fast_tail
            or adaptive_final
            or screen_rows
        )
        control = upload(torch.full((capacity, 1024), torch.nan, dtype=torch.bfloat16))
        control_ids = upload(torch.full((capacity, 2048), -1, dtype=torch.int32))
        if paired and screen_rows:
            options["paired"] = False
        # Check a tiled stream against the original chronological keys
        # in row-major storage, including the scalar refinement pass.
        baseline = [*state[:-1], upload(keys)] if tiled_scan else state
        with patch.object(kv_format, "TILED_INDEX", kv_format.TILED_INDEX and not tiled_scan):
            reference = bind(
                mesh,
                inputs,
                control,
                *baseline,
                block,
                selected=control_ids,
                **{
                    **options,
                    "max_scores": False,
                    "probe": None,
                    "four_head_refine": False,
                    "sparse_table": False,
                    "relay_depth": 1,
                    "chain_relay": False,
                    "short_chain": False,
                    "resident_four": False,
                    "resident_early": False,
                    "resident_bins": False,
                    "resident_append": False,
                    "tail_order": False,
                    "hit_path": False,
                    "idle_bins": False,
                    "pilot_lanes": False,
                    "pilot_pool": False,
                    "pilot_tiles": False,
                    "band_cutoff": False,
                    "score_ahead": 0,
                    "feed_ahead": False,
                    "split_feed": False,
                    "balance_readers": False,
                    "pack_blend": False,
                    "fold_mask": False,
                    "twin_score": False,
                    "twin_pack": False,
                    "team_refine": False,
                    "lane_cutoff": False,
                    "rank_window": False,
                    "fused_window": False,
                    "source_order": False,
                    "direct_rank": False,
                    "pair_digits": False,
                },
            )
        reference()
        assert torch.equal(read(control).view(torch.int32), got.view(torch.int32))
        for expected, actual in zip(
            ttnn.get_device_tensors(control_ids), ttnn.get_device_tensors(selected), strict=True
        ):
            assert torch.equal(ttnn.to_torch(expected), ttnn.to_torch(actual))
        print("all output heads and rank-local IDs match the single-sender direct reader and full selection exactly")
    if check_baseline:
        control = upload(torch.full((capacity, 1024), torch.nan, dtype=torch.bfloat16))
        control_ids = upload(torch.full((capacity, 2048), -1, dtype=torch.int32))
        baseline = bind(
            mesh,
            inputs,
            control,
            *state,
            block,
            selected=control_ids,
            params=params,
            worker_limit=workers,
            queries=4 if queries == 8 else queries,
            fabric=fabric,
            shards=2 if shards == 6 else shards // 2 if queries == 8 else shards,
            canonical=canonical,
            early_direct=early_direct,
            refine=refine,
            metadata=state[0] if pad_to else None,
        )
        baseline()
        torch.testing.assert_close(read(control), got, rtol=0, atol=0)
        for rank in ttnn.get_device_tensors(control_ids):
            assert torch.equal(ttnn.to_torch(rank).long(), ids[0])
        print("all heads and index positions match the unpruned four-head path exactly")


def replay_paths(values):
    if values is None:
        return [None]
    paths = []
    for value in values:
        if value.is_dir():
            found = sorted(value.glob("capture_*.pt"))
        elif value.is_file():
            found = [value]
        else:
            found = sorted(Path(name) for name in glob.glob(str(value)))
        if not found:
            raise FileNotFoundError(f"No attention captures for {value}")
        paths.extend(found)
    return paths


def check_case(mesh, args, ckpt, path):
    a = argparse.Namespace(**vars(args))
    replay = None
    if path is None:
        if a.layer is None:
            a.layer = 5
        if a.tokens is None:
            a.tokens = 128
        if a.prefix is None:
            a.prefix = [0, 2027, 4096, 32768]
    else:
        replay = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        assert not a.ties and a.block == 32
        replay["expand_kv"] = a.expand_replay
        assert a.layer is None or replay["layer"] == a.layer
        assert a.prefix is None or replay["prefix"] in a.prefix
        tokens = len(replay["iq"])
        assert a.tokens is None or a.tokens == tokens
        a.layer, a.tokens, a.prefix = replay["layer"], tokens, [replay["prefix"]]
        if a.replay_tail_384:
            assert replay.get("native_bf16") and tokens == 512 and replay["prefix"] + 512 <= 32768
            assert a.queries == a.shards == 4 and a.short_direct and a.four_scatter
            a.tokens, a.prefix = 384, [replay["prefix"] + 128]
        a.check_transport = True
        print("capture", path, "layer", a.layer, flush=True)
    gold = torch.load(a.goldens / f"layer_{a.layer:02d}.pt", map_location="cpu", weights_only=True)

    def w(k):
        return ckpt(f"layers.{a.layer}.attention." + k)

    tensors = projections(gold["attention_input"], w)
    regions = None
    if a.regions:
        other = torch.load(a.regions / f"layer_{a.layer:02d}.pt", map_location="cpu", weights_only=True)
        alternate = projections(other["attention_input"], w)
        regions = torch.cat([alternate[3], tensors[3]])[:1020].chunk(6)
    if a.compare_compaction:
        variants = [(a.global_cutoff, a.spaced_cutoff, active) for active in (False, True)]
    elif a.compare_spacing:
        variants = [(True, spaced, a.adaptive_compact) for spaced in (False, True)]
    elif a.compare_cutoffs:
        variants = [(False, False, False), (True, a.spaced_cutoff, a.adaptive_compact)]
    else:
        variants = [(a.global_cutoff, a.spaced_cutoff, a.adaptive_compact)]
    if (
        a.split_suffix
        or a.paired_counts
        or a.sample_threshold
        or a.fast_compact
        or a.third_direct
        or (a.paired and a.screen_rows)
    ):
        a.check_transport = True
    if any(a.kv_slots):
        assert not a.kv_slots[0] and a.local_kv and a.check_transport
    if a.compare_fast_tiles:
        assert a.short_direct and a.queries == a.shards == 4
        a.check_transport = True
    tests = [
        (*v, use_fast) for v in variants for use_fast in ((False, True) if a.compare_fast_tiles else (a.fast_tiles,))
    ]
    if a.compare_fast_cutoff:
        assert a.global_cutoff
        a.check_transport = True
    configurations = (False, True) if a.compare_fast_cutoff else (a.fast_cutoff,)
    if a.compare_repeat_exit:
        assert a.parallel_select or a.split_suffix or a.screen_rows
        a.check_transport = True
    repeats = (False, True) if a.compare_repeat_exit else (a.repeat_exit,)
    selections = [(repeat, a.zero_scatter) for repeat in repeats]
    if a.compare_zero_scatter:
        assert a.four_scatter and not (a.compare_repeat_exit or a.repeat_exit or a.zero_scatter)
        a.check_transport = True
        selections = [(False, False), (True, False), (False, True)]
    if a.compare_ready:
        assert a.overlap_loader
        a.check_transport = True
    signals = (False, True) if a.compare_ready else (a.pipeline_ready,)
    if a.compare_loaders:
        assert a.multicast_after or a.multicast_index or a.multicast_halves
        a.check_transport = True
    policies = (False, True) if a.compare_loaders else (a.split_loaders,)
    cases = [
        (*test, active, repeat, zero, split, pipeline, slots)
        for test in tests
        for active in configurations
        for repeat, zero in selections
        for split in policies
        for pipeline in signals
        for slots in a.kv_slots
    ]
    for p in a.prefix:
        state = torch.get_rng_state()
        for (
            global_cutoff,
            spaced_cutoff,
            adaptive_compact,
            fast_tiles,
            fast_cutoff,
            repeat_exit,
            zero_scatter,
            split_loaders,
            pipeline_ready,
            kv_slots,
        ) in cases:
            torch.set_rng_state(state)
            print(
                "layer",
                a.layer,
                "prefix",
                p,
                "global cutoff",
                global_cutoff,
                "fast cutoff",
                fast_cutoff,
                "spaced",
                spaced_cutoff,
                "adaptive",
                adaptive_compact,
                "repeat exit",
                repeat_exit,
                "zero scatter",
                zero_scatter,
                "pipeline ready",
                pipeline_ready,
                "split loaders",
                split_loaders,
                "KV slots",
                kv_slots,
                "fast tiles",
                fast_tiles,
                flush=True,
            )
            run(
                mesh,
                p,
                a.tokens,
                a.block,
                tensors,
                w,
                gold,
                a.repeats,
                a.profile or a.scan_profile,
                a.workers,
                a.queries,
                a.fabric,
                a.compressed,
                a.pad_to,
                a.shards,
                a.prune,
                a.compact,
                a.own_queries,
                a.ties,
                a.check_baseline,
                a.canonical,
                a.ordered_bits,
                a.early_direct,
                a.third_direct,
                a.tiled_scan,
                a.early_stream,
                a.interleave_rows,
                a.sfpu_keys,
                a.fast_refine,
                a.four_head_refine,
                a.local_refine,
                a.paired,
                a.burst,
                a.lookahead,
                a.tagged_index,
                a.peer_index,
                a.max_scores,
                a.preload_scores,
                a.full_stripe,
                a.direct,
                a.dump_row,
                a.refine,
                a.split_index,
                a.share_cutoff,
                a.fine_cutoff,
                a.trim_merge,
                a.split_merge,
                a.dense_groups,
                a.block_qk,
                a.split_kv,
                a.kv_pairs,
                a.split_direct,
                a.split_suffix,
                a.implicit_first,
                repeat_exit,
                a.short_direct,
                a.prefetch_index,
                a.scan_profile,
                a.scan_epochs and global_cutoff,
                a.multicast_index,
                a.multicast_quarters,
                a.align_cutoff,
                global_cutoff,
                a.sample_threshold,
                a.pilot_histogram,
                a.pilot_carry,
                a.pilot_tail,
                fast_cutoff and global_cutoff,
                a.lane_cutoff,
                a.fifth_cutoff and global_cutoff,
                spaced_cutoff,
                adaptive_compact,
                a.paired_counts if adaptive_compact else 0,
                a.parallel_select,
                a.dual_sender,
                a.fast_scatter,
                a.four_scatter,
                zero_scatter,
                a.four_consume,
                a.wide_direct,
                a.share_short,
                a.local_kv,
                a.spare_kv,
                a.pipe_kv,
                a.row_exp,
                a.local_index,
                kv_slots,
                fast_tiles,
                a.fast_compact,
                a.half_index,
                a.half_attention,
                a.row_max,
                a.screen_bands,
                a.blend_and_screen,
                a.screen_octets,
                a.fast_tail,
                a.adaptive_final and (adaptive_compact or len(variants) == 1),
                a.multicast_halves,
                split_loaders,
                a.four_slots,
                a.consume_multicast,
                a.overlap_loader,
                a.striped_tail,
                a.shared_tiles,
                a.share_startup,
                a.ring_pairs,
                a.defer_tail,
                a.pair_stream,
                a.flow_ring,
                a.dual_ring,
                a.relay_ring,
                a.peer_signals,
                a.twin_score,
                a.twin_pack,
                a.quick_pull,
                a.chain_relay,
                a.short_chain,
                a.resident_four,
                a.relay_depth,
                a.score_ahead,
                a.short_packet,
                a.feed_ahead,
                a.split_feed,
                a.pack_blend,
                a.fold_mask,
                a.relay_prefetch,
                a.pilot_burst,
                a.pilot_pair,
                a.relay_pilot,
                a.mask_pairs,
                a.hit_path,
                a.idle_bins,
                a.pilot_lanes,
                a.pilot_pool,
                a.band_cutoff,
                a.sparse_table,
                a.team_refine,
                a.rank_window,
                a.fused_window,
                a.source_order,
                a.direct_rank,
                a.pair_digits,
                a.retained_pairs,
                a.window_stream,
                a.pilot_bins,
                a.handoff_tail,
                a.balance_tail,
                a.relay_skew,
                a.local_pilot,
                a.aligned_loaders,
                a.isolated_loaders,
                a.key_masks,
                pipeline_ready,
                a.multicast_tiles,
                a.multicast_after,
                a.detach_at,
                a.check_transport,
                a.screen_rows,
                regions,
                replay,
                decode_workspace=a.decode_workspace,
                pilot_tiles=a.pilot_tiles,
                balance_readers=a.balance_readers,
                dense_pages=a.dense_pages,
                hold_kv=a.hold_kv,
                quick_local=a.quick_local,
                resident_early=a.resident_early,
                resident_bins=a.resident_bins,
                resident_append=a.resident_append,
                tail_order=a.tail_order,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layer", type=int)
    parser.add_argument("--prefix", type=int, nargs="+")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--block", type=int, default=32)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--scan-profile", action="store_true")
    parser.add_argument("--scan-epochs", action="store_true", help="Time all shards and both cutoff barriers")
    parser.add_argument("--multicast-index", action="store_true")
    parser.add_argument("--multicast-quarters", action="store_true")
    parser.add_argument("--align-cutoff", action="store_true")
    parser.add_argument("--global-cutoff", action="store_true")
    samples = parser.add_mutually_exclusive_group()
    samples.add_argument("--sample-threshold", action="store_const", const=1, default=0)
    samples.add_argument("--sample-blocks", dest="sample_threshold", choices=(1, 2, 3, 4), type=int)
    parser.add_argument("--pilot-histogram", choices=(4, 6, 8, 10, 12), type=int, default=0)
    parser.add_argument("--pilot-tail", type=int, default=0)
    parser.add_argument("--pilot-carry", action="store_true")
    parser.add_argument("--fast-cutoff", action="store_true")
    parser.add_argument("--lane-cutoff", action="store_true")
    parser.add_argument("--fifth-cutoff", action="store_true")
    parser.add_argument("--spaced-cutoff", action="store_true")
    parser.add_argument("--adaptive-compact", action="store_true")
    parser.add_argument("--paired-counts", type=int, choices=(0, 1, 2), default=0)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--regions", type=Path, help="Project six non-overlapping segments from two golden inputs")
    cases.add_argument(
        "--replay",
        type=Path,
        action="extend",
        nargs="+",
        help="Replay every supplied capture, directory or glob on one mesh",
    )
    compare_modes = parser.add_mutually_exclusive_group()
    compare_modes.add_argument(
        "--compare-compaction", action="store_true", help="Run both full-list fallbacks with identical inputs"
    )
    compare_modes.add_argument(
        "--compare-spacing", action="store_true", help="Run global cutoff at both spacings with identical inputs"
    )
    compare_modes.add_argument(
        "--compare-cutoffs", action="store_true", help="Run original then global cutoff with identical inputs"
    )
    compare_modes.add_argument("--compare-fast-cutoff", action="store_true", help="Compare exact quantile methods")
    compare_modes.add_argument("--compare-fast-tiles", action="store_true", help="Compare BF16 tilizers on one input")
    parser.add_argument("--parallel-select", action="store_true")
    parser.add_argument("--dual-sender", action="store_true")
    parser.add_argument("--fast-scatter", action="store_true")
    parser.add_argument("--four-scatter", action="store_true")
    parser.add_argument("--zero-scatter", action="store_true")
    parser.add_argument(
        "--compare-zero-scatter",
        action="store_true",
        help="Compare full, repeat-exit and zero-scatter passes on identical inputs",
    )
    parser.add_argument(
        "--replay-tail-384", action="store_true", help="Check the final 384 rows of native short BF16 captures"
    )
    parser.add_argument("--four-consume", action="store_true")
    parser.add_argument("--wide-direct", action="store_true")
    parser.add_argument("--decode-workspace", action="store_true", help="Use the served decode buffer for the relay")
    parser.add_argument("--share-short", action="store_true")
    parser.add_argument("--local-kv", action="store_true")
    parser.add_argument("--spare-kv", action="store_true")
    parser.add_argument("--pipe-kv", action="store_true")
    parser.add_argument("--quick-local", action="store_true")
    parser.add_argument("--row-exp", action="store_true")
    parser.add_argument("--dense-pages", action="store_true")
    parser.add_argument("--hold-kv", action="store_true")
    parser.add_argument("--kv-slots", type=int, nargs="+", choices=(0, 2, 4), default=[0])
    parser.add_argument("--local-index", type=int, choices=(0, 1, 2, 4, 8), default=0)
    parser.add_argument("--fast-tiles", action="store_true")
    parser.add_argument("--fast-compact", action="store_true")
    parser.add_argument("--half-index", action="store_true")
    parser.add_argument("--half-attention", action="store_true")
    parser.add_argument("--row-max", action="store_true")
    parser.add_argument("--screen-bands", action="store_true")
    parser.add_argument("--blend-and-screen", action="store_true")
    parser.add_argument("--screen-octets", action="store_true")
    parser.add_argument("--fast-tail", action="store_true")
    parser.add_argument("--adaptive-final", action="store_true")
    parser.add_argument("--multicast-halves", action="store_true")
    parser.add_argument("--split-loaders", action="store_true")
    compare_modes.add_argument("--compare-loaders", action="store_true", help="Compare multicast source NoCs")
    parser.add_argument("--four-slots", action="store_true")
    parser.add_argument("--consume-multicast", action="store_true")
    parser.add_argument("--overlap-loader", action="store_true")
    parser.add_argument("--striped-tail", action="store_true")
    parser.add_argument("--shared-tiles", action="store_true")
    parser.add_argument("--share-startup", action="store_true")
    parser.add_argument("--ring-pairs", type=int, choices=(0, 2, 3), default=0)
    parser.add_argument("--defer-tail", type=int, choices=(0, 8192, 16384, 20480), default=0)
    parser.add_argument("--pair-stream", action="store_true")
    parser.add_argument("--flow-ring", action="store_true")
    parser.add_argument("--dual-ring", action="store_true")
    parser.add_argument("--relay-depth", type=int, choices=(1, 3), default=1)
    parser.add_argument("--chain-relay", action="store_true")
    parser.add_argument("--short-chain", action="store_true")
    parser.add_argument("--resident-four", action="store_true")
    parser.add_argument("--resident-early", action="store_true")
    parser.add_argument("--resident-bins", action="store_true")
    parser.add_argument("--resident-append", action="store_true")
    parser.add_argument("--tail-order", action="store_true")
    parser.add_argument("--relay-ring", action="store_true")
    parser.add_argument("--peer-signals", action="store_true")
    parser.add_argument("--twin-score", action="store_true")
    parser.add_argument("--twin-pack", action="store_true")
    parser.add_argument("--score-ahead", type=int, choices=(0, 24, 48, 96), default=0)
    parser.add_argument("--quick-pull", action="store_true")
    parser.add_argument("--feed-ahead", action="store_true")
    parser.add_argument("--split-feed", action="store_true")
    parser.add_argument("--balance-readers", action="store_true")
    parser.add_argument("--short-packet", action="store_true")
    parser.add_argument("--pack-blend", action="store_true")
    parser.add_argument("--fold-mask", action="store_true")
    parser.add_argument("--relay-prefetch", action="store_true")
    parser.add_argument("--pilot-burst", action="store_true")
    parser.add_argument("--pilot-pair", action="store_true")
    parser.add_argument("--relay-pilot", action="store_true")
    parser.add_argument("--mask-pairs", action="store_true")
    parser.add_argument("--idle-bins", action="store_true")
    parser.add_argument("--pilot-lanes", action="store_true")
    parser.add_argument("--pilot-pool", action="store_true")
    parser.add_argument("--pilot-tiles", action="store_true")
    parser.add_argument("--band-cutoff", action="store_true")
    parser.add_argument("--hit-path", action="store_true")
    parser.add_argument("--sparse-table", action="store_true")
    parser.add_argument("--team-refine", action="store_true")
    parser.add_argument("--rank-window", action="store_true")
    parser.add_argument("--fused-window", action="store_true")
    parser.add_argument("--source-order", action="store_true")
    parser.add_argument("--direct-rank", action="store_true")
    parser.add_argument("--pair-digits", action="store_true")
    parser.add_argument("--retained-pairs", action="store_true")
    parser.add_argument("--window-stream", action="store_true")
    parser.add_argument("--pilot-bins", action="store_true")
    parser.add_argument("--handoff-tail", action="store_true")
    parser.add_argument("--balance-tail", action="store_true")
    parser.add_argument("--relay-skew", action="store_true")
    parser.add_argument("--local-pilot", action="store_true")
    parser.add_argument("--aligned-loaders", action="store_true")
    parser.add_argument("--isolated-loaders", action="store_true")
    parser.add_argument("--key-masks", action="store_true")
    parser.add_argument("--pipeline-ready", action="store_true")
    compare_modes.add_argument("--compare-ready", action="store_true", help="Compare ready signal barriers")
    parser.add_argument("--multicast-tiles", action="store_true")
    parser.add_argument("--multicast-after", type=int, default=0)
    parser.add_argument("--detach-at", type=int, default=0)
    parser.add_argument("--screen-rows", action="store_true")
    parser.add_argument("--check-transport", action="store_true")
    parser.add_argument("--workers", type=int, default=110)
    parser.add_argument("--queries", type=int, default=4)
    parser.add_argument("--fabric", action="store_true")
    parser.add_argument("--prune", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--own-queries", action="store_true")
    parser.add_argument("--share-cutoff", action="store_true")
    parser.add_argument("--fine-cutoff", action="store_true")
    parser.add_argument("--trim-merge", action="store_true")
    parser.add_argument("--split-merge", action="store_true")
    parser.add_argument("--dense-groups", action="store_true")
    parser.add_argument("--block-qk", action="store_true")
    parser.add_argument("--kv-pairs", action="store_true")
    parser.add_argument("--split-kv", action="store_true")
    parser.add_argument("--split-suffix", action="store_true")
    parser.add_argument("--implicit-first", action="store_true")
    parser.add_argument("--repeat-exit", action="store_true")
    parser.add_argument("--compare-repeat-exit", action="store_true")
    parser.add_argument("--split-direct", action="store_true")
    parser.add_argument("--short-direct", action="store_true")
    parser.add_argument("--prefetch-index", action="store_true")
    parser.add_argument("--split-index", action="store_true")
    parser.add_argument("--refine", action=argparse.BooleanOptionalAction)
    parser.add_argument("--dump-row", type=int)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--burst", action="store_true")
    parser.add_argument("--lookahead", action="store_true")
    parser.add_argument("--tagged-index", action="store_true")
    parser.add_argument("--peer-index", action="store_true")
    parser.add_argument("--max-scores", action="store_true")
    parser.add_argument("--preload-scores", action="store_true")
    parser.add_argument("--full-stripe", action="store_true")
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument("--ordered-bits", action="store_true")
    parser.add_argument("--third-direct", action="store_true")
    parser.add_argument("--tiled-scan", action="store_true")
    parser.add_argument("--early-stream", action="store_true")
    parser.add_argument("--interleave-rows", action="store_true")
    parser.add_argument("--sfpu-keys", action="store_true")
    parser.add_argument("--early-direct", action="store_true")
    parser.add_argument("--fast-refine", action="store_true")
    parser.add_argument("--four-head-refine", action="store_true")
    parser.add_argument("--local-refine", action="store_true")
    parser.add_argument("--check-baseline", action="store_true")
    parser.add_argument("--ties", action="store_true")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--expand-replay", action="store_true", help="Store recorded K/V values as BF16")
    parser.add_argument("--pad-to", type=int)
    a = parser.parse_args()
    if a.tail_order:
        if not (
            a.shards == 6 and a.rank_window and a.handoff_tail and a.ordered_bits and a.split_merge and a.trim_merge
        ):
            parser.error("--tail-order requires the trimmed six-shard rank window with ordered tail handoff")
        if a.source_order or a.fused_window or a.direct_rank or a.pair_digits:
            parser.error("--tail-order needs the ordinary rank window and sort fallback")
        a.check_transport = True
    if a.resident_append:
        if not (a.resident_four and a.hit_path and a.shards == 6 and not a.compressed):
            parser.error("--resident-append requires --resident-four --hit-path with six BF16 shards")
        a.check_transport = True
    if a.resident_bins:
        if not (a.resident_four and a.idle_bins):
            parser.error("--resident-bins requires --resident-four --idle-bins")
        a.check_transport = True
    if a.resident_early:
        if not a.resident_four:
            parser.error("--resident-early requires --resident-four")
        a.check_transport = True
    if a.balance_readers:
        if not (a.relay_ring and a.peer_signals and a.aligned_loaders and a.dual_sender and a.split_index) or (
            a.chain_relay or a.short_chain or a.resident_four or a.compressed
        ):
            parser.error("--balance-readers requires the BF16 16-reader relay")
        a.check_transport = True
    if a.decode_workspace:
        if not (a.relay_depth == 3 and a.relay_ring) or a.compressed or a.wide_direct:
            parser.error("--decode-workspace needs --relay-depth 3 and --relay-ring with BF16")
        a.check_transport = True
    if a.replay_tail_384 and (not a.replay or a.compressed or a.expand_replay or a.pad_to or a.tokens is not None):
        parser.error("--replay-tail-384 needs a native BF16 --replay with its original length")
    if a.expand_replay and (a.compressed or not a.replay):
        parser.error("--expand-replay requires --replay and a BF16 cache")
    if a.scan_epochs:
        assert a.global_cutoff
        a.scan_profile = True
    torch.set_num_threads(4)
    torch.manual_seed(30)
    ckpt = Checkpoint(snapshot_path())
    if a.tiled_scan:
        kv_format.TILED_INDEX = True
        a.check_transport = True
    captures = replay_paths(a.replay)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        for path in captures:
            check_case(mesh, a, ckpt, path)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Compare complete DSA prompt launches against equivalent four-head windows."""

import argparse
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import Attention
from ...dispatch import DEFAULT_RING_KIB, worker_l1_size
from ...gdp.connection import Exchange
from ...gdp.mixer import WINDOW, ProjectionPair
from ...kv_order import permute
from ...mixer import Mixer
from ...runtime import Runtime
from .. import cache as kv_format
from ..cache import allocate as compressed_cache
from ..check import extend, pack_cache, projections
from .stage import DSA, allocate, norm_strip


@torch.inference_mode()
def check(mesh, ckpt, args):
    torch.manual_seed(79)
    rt = Runtime(mesh, sampler=False)
    gold = torch.load(args.goldens / f"layer_{args.layer:02d}.pt", weights_only=True, mmap=True)
    rows = args.rows
    piece = args.piece
    assert rows >= piece and rows % piece == 0
    capacity = max(32768, max(args.prefix) + rows)
    blocks = (capacity + 31) // 32
    table = rt.zeros(1, max(args.table_width, 32 * ((blocks + 31) // 32)))
    pages = 1 + torch.randperm(blocks)
    pt = torch.zeros((1, table.shape[-1]), dtype=torch.int32)
    pt[0, :blocks] = pages
    rt.put(table, pt)
    slots = (pages[:, None] * 32 + torch.arange(32)).flatten()
    meta = rt.zeros(1, 32)
    layer = Mixer(mesh, ckpt, args.layer, Attention, readers=3)
    exchange = Exchange(mesh, links=2).reserve(rows)
    original = len(gold["input"])
    order = torch.cat([torch.randperm(original) for _ in range((rows + original - 1) // original)])[:rows]
    input_rows = gold["input"][order].flatten(0, 1)
    _, kv, _, ik, _ = projections(gold["attention_input"], lambda key: ckpt(f"layers.{args.layer}.attention." + key))
    arena = (blocks + 1) * 32

    workspace = None
    if args.decode_workspace or DSA.hold_kv:
        from ...moe.ahead import workspace as allocate_workspace

        workspace = allocate_workspace(mesh)
    sibling = []

    probe = None

    def setup(n, control, *, six=False, rolling=False, edges=None):
        nonlocal probe
        stage = DSA.from_decode(layer.stage)
        if control:
            stage.norm_cores = norm_strip(8)
        pair = ProjectionPair(layer, stage)
        if control:
            pair.dsa_mode = 0
            pair.stage.canonical |= pair.stage.hybrid
            pair.stage.fast_refine = False
            pair.stage.four_head_refine = False
            pair.stage.tiled_scan = False
            pair.stage.local_refine = False
            pair.stage.multicast_index = False
            pair.stage.multicast_quarters = False
            pair.stage.align_cutoff = False
            pair.stage.global_cutoff = False
            pair.stage.fifth_cutoff = False
            pair.stage.spaced_cutoff = False
            pair.stage.adaptive_compact = False
            pair.stage.parallel_select = False
            pair.stage.dual_sender = False
            pair.stage.fast_scatter = False
            pair.stage.four_scatter = False
            pair.stage.zero_scatter = False
            pair.stage.four_consume = False
            pair.stage.pull_rows = 1
            pair.stage.paired_up = False
            pair.stage.overlap_projections = False
            pair.stage.shared_strips = False
            pair.stage.down128 = False
            pair.stage.prefetch_panels = False
            pair.stage.retain_down = False
            pair.stage.stash_up = 0
            pair.stage.tiled_up = False
            pair.stage.join_first = False
            pair.stage.share_short = False
            pair.stage.local_kv = False
            pair.stage.spare_kv = False
            pair.stage.pipe_kv = False
            pair.stage.quick_local = False
            pair.stage.row_exp = False
            pair.stage.dense_pages = False
            pair.stage.hold_kv = False
            pair.stage.local_index = 0
            pair.stage.kv_slots = 0
            pair.stage.fast_tiles = False
            pair.stage.half_index = False
            pair.stage.half_attention = False
            pair.stage.row_max = False
            pair.stage.screen_bands = False
            pair.stage.early_stream = False
            pair.stage.blend_and_screen = False
            pair.stage.fast_cutoff = False
            pair.stage.sample_threshold = 0
            pair.stage.pilot_carry = False
            pair.stage.pilot_tail = 0
            pair.stage.paired_counts = 0
            pair.stage.screen_octets = False
            pair.stage.fast_tail = False
            pair.stage.adaptive_final = False
            pair.stage.multicast_halves = False
            pair.stage.split_loaders = False
            pair.stage.four_slots = False
            pair.stage.consume_multicast = False
            pair.stage.overlap_loader = False
            pair.stage.striped_tail = False
            pair.stage.shared_tiles = False
            pair.stage.share_startup = False
            pair.stage.ring_pairs = 0
            pair.stage.defer_tail = 0
            pair.stage.pair_stream = False
            pair.stage.flow_ring = False
            pair.stage.dual_ring = False
            pair.stage.relay_ring = False
            pair.stage.relay_depth = 1
            pair.stage.chain_relay = False
            pair.stage.short_chain = False
            pair.stage.resident_four = False
            pair.stage.resident_early = False
            pair.stage.resident_bins = False
            pair.stage.resident_append = False
            pair.stage.tail_order = False
            pair.stage.peer_signals = False
            pair.stage.twin_score = False
            pair.stage.twin_pack = False
            pair.stage.quick_pull = False
            pair.stage.score_ahead = 0
            pair.stage.short_packet = False
            pair.stage.feed_ahead = False
            pair.stage.split_feed = False
            pair.stage.balance_readers = False
            pair.stage.pack_blend = False
            pair.stage.fold_mask = False
            pair.stage.relay_prefetch = False
            pair.stage.pilot_burst = False
            pair.stage.pilot_pair = False
            pair.stage.relay_pilot = False
            pair.stage.mask_pairs = False
            pair.stage.hit_path = False
            pair.stage.idle_bins = False
            pair.stage.pilot_pool = False
            pair.stage.pilot_tiles = False
            pair.stage.pilot_lanes = False
            pair.stage.band_cutoff = False
            pair.stage.sparse_table = False
            pair.stage.team_refine = False
            pair.stage.rank_window = False
            pair.stage.fused_window = False
            pair.stage.source_order = False
            pair.stage.direct_rank = False
            pair.stage.pair_digits = False
            pair.stage.retained_pairs = False
            pair.stage.window_stream = False
            pair.stage.pilot_bins = False
            pair.stage.balance_tail = False
            pair.stage.relay_skew = False
            pair.stage.handoff_tail = False
            pair.stage.local_pilot = False
            pair.stage.aligned_loaders = False
            pair.stage.isolated_loaders = False
            pair.stage.key_masks = False
            pair.stage.pipeline_ready = False
            pair.stage.multicast_tiles = False
            pair.stage.multicast_after = 0
            pair.stage.detach_at = 0
            pair.stage.screen_rows = False
            pair.stage.ordered_bits = False
            pair.stage.hybrid = False
            pair.stage.hybrid_native = False
            pair.stage.own_queries = False
            pair.stage.paired = False
            pair.stage.burst = False
            pair.stage.lookahead = False
            pair.stage.tagged_index = False
            pair.stage.peer_index = False
            pair.stage.max_scores = False
            pair.stage.preload_scores = False
            pair.stage.full_stripe = False
            pair.stage.compact = False
            pair.stage.direct = False
            pair.stage.dense_groups = False
            pair.stage.block_qk = False
            pair.stage.qk_row = False
            pair.stage.pv_row = False
            pair.stage.sfpu_keys = False
            pair.stage.split_kv = False
            pair.stage.kv_pairs = False
            pair.stage.split_direct = False
            pair.stage.split_suffix = False
            pair.stage.implicit_first = False
            pair.stage.repeat_exit = False
            pair.stage.split_pair_suffix = False
            pair.stage.split_small_suffix = False
            pair.stage.short_direct = False
            pair.stage.windows384 = False
            pair.stage.long_shards = None
            pair.stage.split_merge = False
        if pair.stage.hold_kv:
            assert workspace is not None and not args.decode_workspace and n == 4096
            pair.stage.kv_workspace = workspace
        if workspace is not None and pair.stage.relay_depth == 3:
            pair.stage.relay_workspace = workspace
        if six:
            from .overlay import Probe

            probe = pair.stage.overlay = Probe(pair, rt, gate=args.gate_six, tail=args.tail_six)
        src, dst = [allocate(mesh, 3 * n, 3072) for _ in range(2)]
        kv_buffer = compressed_cache(mesh, arena // 32, 32) if args.compressed else allocate(mesh, arena, 512)
        cache = kv_buffer, allocate(mesh, arena, 128), 32
        rt.put(src, input_rows[: 3 * n])
        with patch.object(kv_format, "TILED_INDEX", kv_format.TILED_INDEX and not control):
            if rolling:
                from ...cache_size import ExtendedConversationPool
                from .overlay import rolling as rolling_windows

                binder = (
                    rolling_windows.bind_extended
                    if table.shape[-1] * 32 == ExtendedConversationPool.length
                    else rolling_windows.bind
                )
                run, normalized, update = binder(
                    pair,
                    exchange,
                    src,
                    dst,
                    n,
                    metadata=meta,
                    cache=cache,
                    table=table,
                    tail=args.roll_six,
                    edges=edges,
                )
            else:
                run, normalized, update = pair.bind_wide(exchange, src, dst, n, metadata=meta, cache=cache, table=table)
        if args.paired_down and n in (128, 512):
            # These exact widths each bind one (up, attention, down) triplet.
            # An adjacent pair needs two windows, checked at 2048 and 4096.
            assert not stage.overlap_projections and len(run.parts) == 3
            assert all(callable(op) for op in run.parts)
        if stage.overlap_projections and not rolling:
            assert run.overlaps > 0
            print("adjacent projection pairs", run.overlaps, flush=True)
        return src, dst, cache, run, (update, normalized)

    pair_probe = None
    if args.paired_adjacent:
        from . import adjacent
        from .time_adjacent import TimingAdjacent

        pair_probe = TimingAdjacent(args.paired_adjacent, args.profile_adjacent)
        variants = [setup(piece, True)]
        with (
            patch.object(DSA, "adjacent_schedule", args.paired_adjacent),
            patch.object(adjacent, "bind", pair_probe.observe),
        ):
            variants.append(setup(rows, False))
        sibling.append(setup(rows, False))
        assert variants[1][3].overlaps == sibling[0][3].overlaps == 10
    elif args.paired_first:
        from . import adjacent
        from .time_first import TimingFirst

        pair_probe = TimingFirst()
        with patch.object(adjacent, "sequence", pair_probe.observe), patch.object(adjacent, "bind", pair_probe.capture):
            variants = [setup(piece, True), setup(rows, False)]
        with patch.object(DSA, "join_first", False):
            sibling.append(setup(rows, False))
        assert variants[1][3].overlaps == 10 and sibling[0][3].overlaps == 9
    elif args.paired_tiles:
        from . import adjacent
        from .time_tiles import TimingTiles

        pair_probe = TimingTiles()
        with patch.object(adjacent, "bind", pair_probe.observe):
            variants = [setup(piece, True), setup(rows, False)]
        assert len(pair_probe.calls) == 9
        with patch.object(DSA, "tiled_up", False):
            sibling.append(setup(rows, False))
    elif args.time_pair:
        from . import adjacent
        from .time_pair import TimingPair

        pair_probe = TimingPair()
        with patch.object(adjacent, "bind", pair_probe.observe):
            variants = [setup(piece, True), setup(rows, False)]
    else:
        variants = [setup(piece, True), setup(rows, False, rolling=bool(args.roll_edges))]
    if args.paired_resident:
        with patch.multiple(DSA, resident_four=False, resident_early=False, resident_bins=False, resident_append=False):
            sibling.append(setup(rows, False))
    if args.paired_resident_append:
        with patch.object(DSA, "resident_append", False):
            sibling.append(setup(rows, False))
    if args.paired_resident_bins:
        with patch.object(DSA, "resident_bins", False):
            sibling.append(setup(rows, False))
    if args.paired_tail_order:
        with patch.object(DSA, "tail_order", False):
            sibling.append(setup(rows, False))
    if args.paired_chain:
        depth = 1 if DSA.short_chain else 3
        with patch.multiple(DSA, chain_relay=False, short_chain=False, relay_depth=depth):
            sibling.append(setup(rows, False))
    if args.paired_depth:
        with patch.object(DSA, "relay_depth", 1):
            sibling.append(setup(rows, False))
    if args.paired_readers:
        with patch.object(DSA, "balance_readers", False):
            sibling.append(setup(rows, False))
    if args.paired_split_feed:
        with patch.object(DSA, "split_feed", False):
            sibling.append(setup(rows, False))
    if args.paired_feed:
        with patch.object(DSA, "feed_ahead", False):
            sibling.append(setup(rows, False))
    if args.paired_kv_phase:
        assert not kv_format.KV_PHASE
        with patch.object(kv_format, "KV_PHASE", True):
            sibling.append(setup(rows, False))
    if args.roll_six:
        sibling.append(setup(rows, False, rolling=True, edges=args.roll_edges))
    if args.paired_pack or args.paired_fold or args.paired_digits:
        attr = "pair_digits" if args.paired_digits else "fold_mask" if args.paired_fold else "pack_blend"
        with patch.object(DSA, attr, False):
            sibling.append(setup(rows, False))
    if args.paired_ahead:
        with patch.object(DSA, "score_ahead", 0):
            sibling.append(setup(rows, False))
    if args.paired_pilot:
        with patch.multiple(DSA, pilot_lanes=False, pilot_pool=False, pilot_tiles=False, band_cutoff=False):
            sibling.append(setup(rows, False))
    if args.paired_bins:
        with patch.object(DSA, "idle_bins", False):
            sibling.append(setup(rows, False))
    if args.paired_direct_rank:
        use_order = args.paired_direct_rank == "order"
        with patch.multiple(DSA, direct_rank=False, source_order=use_order, fused_window=use_order):
            sibling.append(setup(rows, False))
    if args.paired_order:
        with patch.object(DSA, "source_order", False):
            sibling.append(setup(rows, False))
    if args.paired_window:
        with patch.object(DSA, "fused_window", False):
            sibling.append(setup(rows, False))
    if args.paired_hits:
        with patch.object(DSA, "hit_path", False):
            sibling.append(setup(rows, False))
    if args.paired_down:
        with patch.object(DSA, "retain_down", False):
            sibling.append(setup(rows, False))
    if args.paired_zero:
        with patch.object(DSA, "zero_scatter", False), patch.object(DSA, "repeat_exit", True):
            sibling.append(setup(rows, False))
    if args.paired_quick_local:
        with patch.object(DSA, "quick_local", False):
            sibling.append(setup(rows, False))
    if args.paired_held_kv:
        with patch.object(DSA, "hold_kv", False):
            sibling.append(setup(rows, False))
    if args.paired_dense_pages:
        with patch.object(DSA, "dense_pages", False):
            sibling.append(setup(rows, False))
    if args.paired_gather:
        with patch.object(DSA, "pipe_kv", False), patch.object(DSA, "row_exp", False):
            sibling.append(setup(rows, False))
    if args.paired_spares:
        with patch.object(DSA, "spare_kv", False):
            sibling.append(setup(rows, False))
    if args.paired_consume:
        with patch.object(DSA, "four_consume", False):
            sibling.append(setup(rows, False))
    if args.paired_scatter:
        assert DSA.four_scatter and DSA.fast_scatter and not args.parts
        with patch.object(DSA, "four_scatter", False):
            sibling.append(setup(rows, False))
    if args.six_core:
        assert not (args.parts or args.paired_scatter or args.compressed or DSA.overlap_projections)
        assert rows == piece == WINDOW and DSA.long_shards == 6
        sibling.append(setup(rows, False, six=True))
    for index, x in enumerate((kv, ik)):
        data = torch.full((arena, x.shape[1]), 0.125, dtype=torch.bfloat16)
        data[slots] = extend(x, len(slots)).bfloat16()
        if args.compressed and index == 0:
            data = pack_cache(data)
        for which, (_, _, cache, _, _) in enumerate(variants + sibling):
            if args.paired_kv_phase and index == 0 and which == 2:
                rt.put(cache[index], permute(data))
            else:
                rt.put(cache[index], kv_format.pack_index(data) if which and index == 1 else data)
    for _, _, _, op, _ in variants + sibling:
        op()
    rt.sync()

    if probe is not None:
        probe.poison()
        probe.alone()
        rt.sync()
        probe.verify()
        print("identical standalone W1 and W2 projections", flush=True)

    def set_input(start, count):
        value = torch.zeros(1, 32, dtype=torch.int32)
        value[0, :3] = torch.tensor([start, 0, count])
        rt.put(meta, value)

    def outputs(i, count):
        _, dst, _, _, (update, normalized) = (variants + sibling)[i]
        out = []
        for tensor, n in ((dst, 3 * count), (update, count), (normalized, count)):
            values = [ttnn.to_torch(t)[:n].clone() for t in ttnn.get_device_tensors(tensor)]
            assert torch.isfinite(values[0]).all()
            assert all(torch.equal(values[0], v) for v in values[1:])
            if (
                args.roll_six
                or args.paired_hits
                or args.paired_window
                or args.paired_direct_rank
                or args.paired_order
                or args.paired_pack
                or args.paired_digits
                or args.paired_ahead
                or args.paired_bins
                or args.paired_pilot
                or args.paired_kv_phase
                or args.paired_feed
                or args.paired_split_feed
                or args.paired_readers
                or args.paired_depth
                or args.paired_chain
                or args.paired_resident
                or args.paired_resident_bins
                or args.paired_resident_append
                or args.paired_tail_order
                or args.paired_fold
                or args.paired_first
                or args.paired_tiles
                or args.paired_adjacent
                or args.paired_quick_local
                or args.paired_held_kv
                or args.paired_dense_pages
            ):
                assert len(values) == 4 and all(
                    torch.equal(values[0].view(torch.uint8), v.view(torch.uint8)) for v in values[1:]
                )
            out.append(values[0])
        return out

    traces = []
    try:
        for _, _, _, op, _ in variants + sibling:
            traces.append(rt.capture(op))
        if args.parts:
            for op in variants[1][3].parts:
                traces.append(rt.capture(op))
        if probe is not None:
            for op in [*variants[1][3].parts, probe.alone, sibling[0][3].parts[1]]:
                traces.append(rt.capture(op))
        lengths = {0, 1, min(rows, 513), rows - 7, rows}
        if args.paired_first or args.paired_tiles or args.paired_adjacent:
            lengths.update((255, 256, 640, 641, 3712, 3713))
        if args.paired_held_kv or args.paired_quick_local:
            lengths.update((255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049, 3712, 3713))
        if args.paired_dense_pages:
            lengths.update((255, 256, 257, 639, 640, 641, 1792, 1793, 2048, 2049))
        if args.roll_six:
            lengths.update((rows - WINDOW, rows - 128))
        for prefix in args.prefix:
            for valid in sorted(lengths):
                set_input(prefix, valid)
                rt.replay(traces[1])
                rt.sync()
                whole = outputs(1, valid)
                if sibling:
                    if probe is not None:
                        probe.poison()
                    if args.roll_six:
                        # Poison both alternates and shared wide scratch after
                        # copying the baseline outputs. Inputs and KV persist.
                        for t in sibling[0][3].scratch:
                            rt.put(t, torch.full(tuple(t.shape), torch.nan, dtype=torch.bfloat16))
                    rt.replay(traces[2])
                    rt.sync()
                    if probe is not None:
                        probe.verify()
                    for x, y in zip(whole, outputs(2, valid), strict=True):
                        assert torch.equal(x, y), ("sibling", prefix, valid)
                        if (
                            args.roll_six
                            or args.paired_hits
                            or args.paired_window
                            or args.paired_direct_rank
                            or args.paired_order
                            or args.paired_pack
                            or args.paired_digits
                            or args.paired_ahead
                            or args.paired_bins
                            or args.paired_pilot
                            or args.paired_kv_phase
                            or args.paired_feed
                            or args.paired_split_feed
                            or args.paired_readers
                            or args.paired_depth
                            or args.paired_chain
                            or args.paired_resident
                            or args.paired_resident_bins
                            or args.paired_resident_append
                            or args.paired_tail_order
                            or args.paired_fold
                            or args.paired_first
                            or args.paired_tiles
                            or args.paired_adjacent
                            or args.paired_quick_local
                            or args.paired_held_kv
                            or args.paired_dense_pages
                        ):
                            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8)), ("bytes", prefix, valid)
                for offset in range(0, valid, piece):
                    count = min(piece, valid - offset)
                    set_input(prefix + offset, count)
                    rt.put(variants[0][0], input_rows[3 * offset : 3 * (offset + piece)])
                    rt.replay(traces[0])
                    rt.sync()
                    for full, small, scale in zip(whole, outputs(0, count), (3, 1, 1), strict=True):
                        expected = full[scale * offset : scale * (offset + count)]
                        assert torch.equal(expected, small), (
                            prefix,
                            valid,
                            offset,
                            scale,
                            (expected - small).abs().max(),
                        )
                print("identical update and residual and normalized input", rows, prefix, valid, flush=True)
            for index in range(2):
                control, full = (ttnn.get_device_tensors(v[2][index]) for v in variants)
                for a, b in zip(full, control, strict=True):
                    got = ttnn.to_torch(a)
                    if index == 1:
                        got = kv_format.unpack_index(got)
                    assert torch.equal(got.view(torch.uint8), ttnn.to_torch(b).view(torch.uint8))
                if sibling:
                    alt = ttnn.get_device_tensors(sibling[0][2][index])
                    if args.paired_kv_phase:
                        assert len(full) == len(alt) == len(control) == 4
                    for a, b in zip(full, alt, strict=True):
                        candidate = ttnn.to_torch(b)
                        if args.paired_kv_phase and index == 0:
                            candidate = permute(candidate)
                        assert torch.equal(ttnn.to_torch(a).view(torch.uint8), candidate.view(torch.uint8))
            print("identical caches", rows, prefix, flush=True)

            tests = [("control", piece), ("candidate", rows)]
            if probe is not None:
                print("identical concurrent W1 and W2 projections", rows, prefix, flush=True)
                tests.extend(
                    (name, rows)
                    for name in (
                        "overlay",
                        "input projection",
                        "attention",
                        "output projection",
                        "six-core",
                        "concurrent",
                    )
                )
            elif args.paired_tail_order:
                tests.append(("radix order after tail ranking", rows))
            elif args.paired_resident_append:
                tests.append(("resident with per-page selection", rows))
            elif args.paired_resident_bins:
                tests.append(("resident without incremental bins", rows))
            elif args.paired_resident:
                tests.append(("ordinary key pulls", rows))
            elif args.paired_chain:
                tests.append(("single-block relay" if DSA.short_chain else "three-block relay", rows))
            elif args.paired_readers:
                tests.append(("original reader NoCs", rows))
            elif args.paired_split_feed:
                tests.append(("one loader input port", rows))
            elif args.paired_feed:
                tests.append(("ordinary loader", rows))
            elif args.paired_depth:
                tests.append(("single-block credits", rows))
            elif args.paired_adjacent:
                tests.append(("ordinary adjacent", rows))
            elif args.paired_first:
                tests.append(("serial first", rows))
            elif args.paired_tiles:
                tests.append(("ordinary W1", rows))
            elif args.paired_kv_phase:
                tests.append(("KV phase", rows))
            elif args.paired_ahead:
                tests.append(("two-page lookahead", rows))
            elif args.paired_pilot:
                tests.append(("original pilot", rows))
            elif args.paired_bins:
                tests.append(("checkpoint histograms", rows))
            elif args.paired_digits:
                tests.append(("single digits", rows))
            elif args.paired_fold:
                tests.append(("independent masks", rows))
            elif args.paired_pack:
                tests.append(("MATH blend", rows))
            elif args.paired_direct_rank:
                tests.append(("source order" if args.paired_direct_rank == "order" else "rank window", rows))
            elif args.paired_order:
                tests.append(("full chronological sort", rows))
            elif args.paired_window:
                tests.append(("local selector", rows))
            elif args.paired_hits:
                tests.append(("scalar hits", rows))
            elif args.paired_zero:
                tests.append(("repeat exit", rows))
            elif args.paired_quick_local:
                tests.append(("uncached coordinates", rows))
            elif args.paired_held_kv:
                tests.append(("without decode workspace", rows))
            elif args.paired_dense_pages:
                tests.append(("row-major dense K/V", rows))
            elif args.paired_gather:
                tests.append(("original gather and softmax", rows))
            elif args.paired_spares:
                tests.append(("workers only", rows))
            elif args.paired_consume:
                tests.append(("two consumers", rows))
            elif args.roll_six:
                tests.append((f"rolling {args.roll_edges}" if args.roll_edges else "rolling", rows))
            elif sibling:
                tests.append(("streamed" if args.paired_down else "two movers", rows))
            if args.parts:
                tests.extend((name, rows) for name in ("input projection", "attention", "output projection"))
            for i, (name, n) in enumerate(tests):
                set_input(prefix, n)
                rt.put((variants + sibling)[i if sibling and i < 3 else min(i, 1)][0], input_rows[: 3 * n])
                rt.sync()
                times = []
                for _ in range(4):
                    begin = time.perf_counter()
                    for _ in range(3):
                        rt.replay(traces[i])
                    rt.sync()
                    times.append((time.perf_counter() - begin) * 1e6 / 3)
                duration = statistics.median(times[1:])
                print(f"{name} DSA {n} rows prefix {prefix} {duration:.3f} us, {duration/n:.3f} us/token", flush=True)
    finally:
        for trace in traces:
            rt.release(trace)
    if pair_probe is not None:
        pair_probe.measure(rt)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("goldens", type=Path)
    p.add_argument(
        "--paired-consume", action="store_true", help="Time original score consumption beside the four-processor trial"
    )
    p.add_argument(
        "--paired-scatter", action="store_true", help="Check and time the two-mover baseline on the same full window"
    )
    p.add_argument(
        "--tail-six",
        type=int,
        default=0,
        choices=(0, 16, 24, 32, 40, 48, 56, 64, 80, 96),
        help="Start W1 this many relay blocks before the end and run W2 on retired relays",
    )
    p.add_argument(
        "--roll-six",
        type=int,
        default=0,
        choices=(0, 16, 24, 32, 40, 48, 56, 64, 80, 96),
        help="Compare rolling W1 and W2 with the baseline, starting W1 this many relay blocks from the end",
    )
    p.add_argument("--roll-edges", choices=("exit", "both"), help="Compare fused boundaries against --roll-six")
    p.add_argument("--gate-six", action="store_true", help="Wait for the index pilot before starting projections")
    p.add_argument("--six-core", action="store_true", help="Probe two projections on idle attention workers")
    p.add_argument("--piece", type=int, choices=(128, 256, 512), default=WINDOW)
    p.add_argument("--table-width", type=int, default=0)
    p.add_argument("--compressed", action="store_true")
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--prefix", type=int, nargs="+", default=[2027, 30720])
    p.add_argument("--parts", action="store_true", help="time individual programs on one 384-row window")
    p.add_argument(
        "--time-pair",
        action="store_true",
        help="After validation, measure non-scoring work omissions in a 384-row adjacent projection",
    )
    p.add_argument(
        "--paired-down",
        action="store_true",
        help="Compare retained and streamed output weights at all standard prompt sizes",
    )
    p.add_argument("--paired-spares", action="store_true", help="Time the original 96-way KV stripe beside --spare-kv")
    p.add_argument("--paired-quick-local", action="store_true", help="Compare against ordinary local address lookup")
    p.add_argument("--paired-held-kv", action="store_true", help="Compare against the original local K/V capacity")
    p.add_argument("--paired-dense-pages", action="store_true", help="Compare against private dense K/V tilization")
    p.add_argument(
        "--paired-gather", action="store_true", help="Also time the baseline without --pipe-kv and --row-exp"
    )
    p.add_argument("--paired-zero", action="store_true", help="Time --repeat-exit beside --zero-scatter")
    p.add_argument("--paired-hits", action="store_true", help="Time the masked pair reader without --hit-path")
    p.add_argument("--paired-window", action="store_true", help="Also time the locally trimmed tail")
    p.add_argument("--paired-direct-rank", choices=("rank", "order"), help="Compare direct ranking to a sibling")
    p.add_argument("--paired-order", action="store_true", help="Also time unconditional chronological sorting")
    p.add_argument("--paired-pack", action="store_true", help="Time MATH and PACK blending on identical inputs")
    p.add_argument("--paired-fold", action="store_true", help="Time independent and interleaved SFPU masks")
    p.add_argument("--paired-digits", action="store_true", help="Compare two-digit histograms to separate passes")
    p.add_argument("--paired-ahead", action="store_true", help="Time the reader with and without --score-ahead")
    p.add_argument("--paired-kv-phase", action="store_true", help="Compare ordinary and page-dependent BF16 KV banks")
    p.add_argument("--paired-bins", action="store_true", help="Time the cutoff with and without --idle-bins")
    p.add_argument("--paired-depth", action="store_true", help="Time three-block credits beside single-block credits")
    p.add_argument("--paired-adjacent", choices=DSA.adjacent_choices, help="Compare against retained W2 and tiled W1")
    p.add_argument("--profile-adjacent", action="store_true", help="Also sweep and profile isolated projection pairs")
    p.add_argument("--paired-tiles", action="store_true", help="Time ordinary W1 beside --tiled-up")
    p.add_argument(
        "--paired-first", action="store_true", help="Compare the 256/384 pair against two serial projections"
    )
    p.add_argument("--paired-pilot", action="store_true", help="Compare pilot and cutoff changes to the original scan")
    p.add_argument("--paired-tail-order", action="store_true", help="Compare the same ranking with radix sorting")
    p.add_argument("--paired-resident-append", action="store_true", help="Compare eight-page resident selection")
    p.add_argument("--paired-resident-bins", action="store_true", help="Compare resident histogram preparation")
    p.add_argument("--paired-resident", action="store_true", help="Compare four resident queries with the same relay")
    p.add_argument("--paired-chain", action="store_true", help="Compare the peer relay with either chain")
    p.add_argument("--paired-readers", action="store_true", help="Compare the same relay with original reader NoCs")
    p.add_argument("--paired-split-feed", action="store_true", help="Compare both loader input ports with one")
    p.add_argument("--paired-feed", action="store_true", help="Compare tagged feeder reads to the ordinary loader")
    p.add_argument(
        "--decode-workspace", action="store_true", help="Put all 15 relay blocks in the decode staging buffer"
    )
    args = p.parse_args()
    if args.decode_workspace and not (
        DSA.relay_depth == 3 and (args.paired_depth or args.roll_six) and not args.compressed
    ):
        p.error("--decode-workspace requires --relay-depth 3 with paired depth or rolling BF16")
    if args.paired_readers and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.balance_readers
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_readers")
    ):
        p.error("--paired-readers needs --balance-readers on six-shard BF16 T4096 alone")
    if args.paired_split_feed and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.split_feed and DSA.feed_ahead)
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_split_feed")
    ):
        p.error("--paired-split-feed needs --split-feed with --feed-ahead on six-shard BF16 T4096 alone")
    if args.paired_feed and (
        DSA.split_feed
        or args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.feed_ahead
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_feed")
    ):
        p.error("--paired-feed requires --feed-ahead on six-shard BF16 T4096 without other probes")
    if DSA.chain_relay and args.paired_ahead:
        p.error("--chain-relay needs --score-ahead 24 on both sides")
    if args.paired_bins and DSA.resident_bins:
        p.error("Use --paired-resident-bins to keep --idle-bins enabled on both sides")
    if args.paired_tail_order and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.tail_order
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_tail_order")
    ):
        p.error("--paired-tail-order needs --tail-order on six-shard BF16 T4096 without other probes")
    if args.paired_hits and DSA.resident_append:
        p.error("Use --paired-resident-append to keep --hit-path enabled on both sides")
    if args.paired_resident_append and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.resident_append
        or DSA.long_shards != 6
        or any(
            value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_resident_append"
        )
    ):
        p.error("--paired-resident-append needs --resident-append on six-shard BF16 T4096 without other probes")
    if args.paired_resident_bins and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.resident_bins
        or DSA.long_shards != 6
        or any(
            value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_resident_bins"
        )
    ):
        p.error("--paired-resident-bins needs --resident-bins on six-shard BF16 T4096 without other probes")
    if args.paired_resident and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.resident_four
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_resident")
    ):
        p.error("--paired-resident needs --resident-four on six-shard BF16 T4096 without other probes")
    if args.paired_chain and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or DSA.chain_relay == DSA.short_chain
        or DSA.long_shards != 6
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_chain")
    ):
        p.error("--paired-chain needs either chain on six-shard BF16 T4096 without other probes")
    if args.paired_pilot and (
        any(v for k, v in vars(args).items() if k.startswith("paired_") and k != "paired_pilot")
        or args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.pilot_lanes or DSA.pilot_pool or DSA.band_cutoff)
        or not DSA.mask_pairs
        or DSA.long_shards != 6
    ):
        p.error("--paired-pilot needs a pilot or cutoff change on six-shard BF16 T4096 without other probes")
    if args.profile_adjacent and not args.paired_adjacent:
        p.error("--profile-adjacent needs --paired-adjacent")
    if args.paired_adjacent and (
        any(v for k, v in vars(args).items() if k.startswith("paired_") and k != "paired_adjacent")
        or args.time_pair
        or args.roll_six
        or args.six_core
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or DSA.long_shards
        or DSA.pull_rows != 8
        or DSA.publish_rows != 1
        or not (
            DSA.four_scatter
            and DSA.tiled_up
            and DSA.join_first
            and DSA.retain_down
            and DSA.overlap_projections
            and DSA.windows384
        )
    ):
        p.error(
            "--paired-adjacent requires standard BF16 T4096, --four-scatter --retain-down --tiled-up --join-first and 8-row pulls"
        )
    if args.paired_first and (
        any(v for k, v in vars(args).items() if k.startswith("paired_") and k != "paired_first")
        or args.time_pair
        or args.roll_six
        or args.six_core
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.tiled_up
        or not DSA.join_first
        or not DSA.overlap_projections
        or DSA.long_shards
        or not DSA.windows384
    ):
        p.error("--paired-first requires --join-first on standard BF16 T4096 without other probes")
    if DSA.join_first and args.paired_tiles:
        p.error("Use --paired-first for the asymmetric projection pair")
    if args.paired_tiles and (
        any(v for k, v in vars(args).items() if k.startswith("paired_") and k != "paired_tiles")
        or args.time_pair
        or args.roll_six
        or args.six_core
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.tiled_up
        or not DSA.overlap_projections
        or DSA.long_shards
        or not DSA.windows384
    ):
        p.error("--paired-tiles requires --tiled-up on standard BF16 T4096 without other probes")
    if DSA.tiled_up and (args.time_pair or args.paired_down):
        p.error("Use --paired-tiles to compare adjacent W1")
    if args.paired_depth and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or not DSA.mask_pairs
        or DSA.long_shards != 6
        or DSA.relay_depth != 3
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_depth")
    ):
        p.error("--paired-depth requires --relay-depth 3 on six-shard BF16 T4096 without other probes")
    if args.paired_kv_phase and (
        args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_kv_phase")
    ):
        p.error("--paired-kv-phase requires BF16 KV and one unmodified timing control")
    if (args.paired_pack or args.paired_fold or args.paired_digits or args.paired_ahead or args.paired_bins) and (
        args.paired_order
        or args.paired_window
        or args.paired_hits
        or args.paired_zero
        or args.paired_gather
        or args.paired_spares
        or args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or (args.paired_ahead and (args.paired_pack or args.paired_fold or args.paired_digits or not DSA.score_ahead))
        or (
            args.paired_bins
            and (args.paired_pack or args.paired_fold or args.paired_digits or args.paired_ahead or not DSA.idle_bins)
        )
        or (args.paired_pack and (args.paired_fold or not DSA.pack_blend))
        or (args.paired_fold and not DSA.fold_mask)
        or (args.paired_digits and (args.paired_pack or args.paired_fold or not DSA.pair_digits))
        or not DSA.mask_pairs
        or DSA.long_shards != 6
    ):
        if args.paired_bins:
            p.error("--paired-bins needs --idle-bins on six-shard BF16 T4096 without other probes")
        if args.paired_ahead:
            p.error("--paired-ahead needs --score-ahead on six-shard BF16 T4096 without other probes")
        if args.paired_digits:
            p.error("--paired-digits needs --pair-digits on six-shard BF16 T4096 without other probes")
        if args.paired_fold:
            p.error("--paired-fold requires --fold-mask on the six-shard BF16 T4096 path without other probes")
        p.error("--paired-pack requires --pack-blend on the six-shard BF16 T4096 path without other probes")
    if args.paired_direct_rank and (
        not DSA.direct_rank
        or DSA.source_order
        or DSA.fused_window
        or not DSA.team_refine
        or not DSA.rank_window
        or DSA.long_shards != 6
        or args.compressed
        or args.parts
        or args.time_pair
        or args.six_core
        or args.roll_six
        or args.rows != 4096
        or args.piece != 512
        or any(value for key, value in vars(args).items() if key.startswith("paired_") and key != "paired_direct_rank")
    ):
        p.error("--paired-direct-rank needs --direct-rank on six-shard BF16 T4096 without other probes")
    if args.paired_order and (args.paired_window or not DSA.source_order):
        p.error("--paired-order needs --source-order and cannot be combined with --paired-window")
    if args.paired_window and DSA.source_order:
        p.error("--paired-window requires the regular sort when switching off --fused-window")
    if (args.paired_window or args.paired_order) and (
        args.paired_hits
        or args.paired_zero
        or args.paired_gather
        or args.paired_spares
        or args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.fused_window
        or not DSA.team_refine
        or not DSA.rank_window
        or DSA.long_shards != 6
    ):
        p.error(
            "The window and order comparisons need --fused-window on the BF16 six-shard T4096 layout without other probes"
        )
    if args.paired_hits and (
        args.paired_zero
        or args.paired_gather
        or args.paired_spares
        or args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.hit_path
        or not DSA.mask_pairs
        or DSA.long_shards != 6
    ):
        p.error("--paired-hits needs --hit-path on the BF16 six-shard T4096 layout without other probes")
    if args.paired_zero and (
        args.paired_gather
        or args.paired_spares
        or args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.zero_scatter
        or not DSA.four_scatter
        or DSA.repeat_exit
        or not DSA.windows384
        or DSA.long_shards
    ):
        p.error("--paired-zero needs --zero-scatter on the standard BF16 T4096 layout without other probes")
    if args.paired_scatter and DSA.zero_scatter:
        p.error("--paired-scatter does not use --zero-scatter")
    if args.paired_quick_local and (
        any(value for name, value in vars(args).items() if name.startswith("paired_") and name != "paired_quick_local")
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.decode_workspace
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.quick_local and DSA.pipe_kv and DSA.local_kv and DSA.windows384)
        or not (DSA.local_index == 4 and DSA.parallel_select)
        or DSA.long_shards
        or DSA.spare_kv
        or DSA.kv_slots
    ):
        p.error("--paired-quick-local needs --quick-local and --pipe-kv on standard BF16 T4096 without other probes")
    if (args.paired_held_kv or DSA.hold_kv) and (
        any(value for name, value in vars(args).items() if name.startswith("paired_") and name != "paired_held_kv")
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.decode_workspace
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.hold_kv and DSA.local_kv and DSA.windows384 and DSA.local_index == 4 and DSA.parallel_select)
        or DSA.long_shards
        or DSA.spare_kv
        or DSA.kv_slots
    ):
        p.error("--paired-held-kv needs --hold-kv on the standard BF16 T4096 layout without other probes")
    if args.paired_dense_pages and (
        any(value for name, value in vars(args).items() if name.startswith("paired_") and name != "paired_dense_pages")
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.dense_pages and DSA.local_kv and DSA.windows384)
        or DSA.long_shards
    ):
        p.error("--paired-dense-pages needs --dense-pages on the standard BF16 T4096 layout without other probes")
    if args.paired_gather and (
        args.paired_spares
        or args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not (DSA.pipe_kv or DSA.row_exp)
        or not DSA.local_kv
        or not DSA.windows384
        or DSA.long_shards
    ):
        p.error("--paired-gather needs --pipe-kv or --row-exp on the standard BF16 T4096 layout without other probes")
    if args.paired_spares and (
        args.paired_consume
        or args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.spare_kv
        or not DSA.local_kv
        or not DSA.windows384
        or DSA.long_shards
    ):
        p.error("--paired-spares needs --spare-kv on the standard BF16 T4096 layout without other probes")
    if args.paired_consume and (
        args.paired_down
        or args.paired_scatter
        or args.roll_six
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.four_consume
        or not DSA.windows384
        or DSA.long_shards
    ):
        p.error("--paired-consume needs --four-consume on the standard BF16 T4096 layout without other probes")
    if args.roll_edges and (
        not args.roll_six
        or args.rows != 4096
        or any(value for key, value in vars(args).items() if key.startswith("paired_"))
    ):
        p.error("--roll-edges requires --roll-six on T4096 with no paired probes")
    if args.roll_six and (
        args.paired_down
        or args.paired_scatter
        or args.six_core
        or args.time_pair
        or args.parts
        or args.compressed
        or args.rows not in (1024, 2048, 4096)
        or args.piece != 512
        or DSA.long_shards != 6
        or not DSA.relay_ring
        or not DSA.peer_signals
        or DSA.relay_pilot
        or not DSA.dual_sender
    ):
        p.error(
            "--roll-six needs BF16 six-shard relay peers, dual senders and multiple 512-row windows without other probes"
        )
    if args.paired_down and (
        not DSA.retain_down
        or args.paired_scatter
        or args.parts
        or args.six_core
        or args.time_pair
        or args.rows != 4096
        or args.piece != 512
    ):
        p.error("--paired-down needs --retain-down, --rows 4096 and --piece 512 with no other probes")
    if args.time_pair and (
        args.parts
        or args.six_core
        or args.paired_scatter
        or args.compressed
        or args.rows != 4096
        or args.piece != 512
        or not DSA.windows384
        or not DSA.overlap_projections
        or DSA.retain_down
        or DSA.stash_up
        or DSA.long_shards
    ):
        p.error("--time-pair requires the standard T4096 adjacent projections")
    if args.tail_six and not args.gate_six:
        p.error("--tail-six requires --gate-six")
    if args.gate_six and not args.six_core:
        p.error("--gate-six requires --six-core")
    if args.parts and (args.rows != 384 or args.piece != 128 or not DSA.windows384 or DSA.long_shards):
        p.error("--parts needs the standard --rows 384 --piece 128 layout")
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        if args.paired_down:
            for n in (128, 512, 2048, 4096):
                args.rows = n
                args.piece = min(n, 512)
                if n in (128, 512):
                    with patch.object(DSA, "overlap_projections", False):
                        check(mesh, ckpt, args)
                else:
                    check(mesh, ckpt, args)
        else:
            check(mesh, ckpt, args)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()

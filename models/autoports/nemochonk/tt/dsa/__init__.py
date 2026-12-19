# SPDX-License-Identifier: Apache-2.0
"""One DSA fragment for ttnn.generic_op. No separate gather, top-k or cache op."""

from dataclasses import dataclass
from pathlib import Path

import ttnn

from . import cache

KERNELS = Path(__file__).resolve().parent
WORKERS = 64


@dataclass
class Fragment:
    leaders: list
    cbs: list
    kernels: list
    semaphores: list
    exchange: object | None = None
    norm_peers: list | None = None
    spare: tuple = ()


def bind(
    mesh,
    excluded,
    q,
    k,
    v,
    iq,
    ik,
    mix,
    y,
    pos,
    table,
    kv,
    ik_cache,
    block_size,
    batch=1,
    input_stride=2240,
    output_stride=1024,
    selected=None,
    score_trace=None,
    index_mode=None,
    groups=1,
    chronological=False,
    timing=None,
    norm=None,
    histogram=0,
    probability=0,
    key_vc=None,
    key_network=0,
    prefetch_keys=0,
    tp_history=0,
    tp_packets=0,
    tp_balance=0,
    key_burst=1,
    key_wave=1,
    log_key_vc=False,
    kv_pipeline=0,
    batch_return=0,
    batch_digits=0,
    scan_trial=0,
    projection_peers=(),
    direct=None,
    wave_relay=None,
    index_lead=False,
    batch_index=0,
):
    """Six flat BF16 input addresses and output at (0,1), strides in BF16 elements.

    pos and table are row-major int32 DRAM, one row of absolute positions and
    one row per user respectively. ik_cache is row-major BF16 DRAM. kv is
    either row-major BF16 per slot or one compressed tile per pair of slots. Inputs released by one sem 3 increment on the
    leader. Output ready after eight sem 4 increments on the boundary.
    """
    boundary = ttnn.CoreCoord(0, 1)
    if isinstance(excluded, ttnn.CoreRangeSet):
        excluded = ttnn.corerange_to_cores(excluded, row_wise=True)
    omit = {(c.x, c.y) for c in [boundary, *excluded]}
    grid = mesh.compute_with_storage_grid_size()
    workers = [ttnn.CoreCoord(i, j) for j in range(grid.y) for i in range(grid.x) if (i, j) not in omit]
    available = workers[WORKERS:]
    workers = workers[:WORKERS]
    assert len(workers) == WORKERS
    assert ik_cache.shape[-1] == 128
    assert table.shape[-2] >= batch and pos.shape[-1] >= batch
    assert 1 <= batch <= 16 and block_size > 0
    pos_bytes, table_bytes = pos.shape[-1] * 4, table.shape[-1] * 4
    assert pos_bytes <= 2048 and table_bytes <= 512 * 1024
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers])
    plus_boundary = cores.merge(ttnn.CoreRangeSet([ttnn.CoreRange(boundary, boundary)]))

    def packed(c):
        p = mesh.worker_core_from_logical_core(c)
        return (p.x << 16) | p.y

    peers = list(map(packed, workers))
    semaphores = [
        ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, plus_boundary if i <= 4 else cores, 0) for i in range(3, 12)
    ]

    # All workers reserve the same CBs. Remote writes use the sender's own
    # base + offset, so every CB used as a mailbox has a full cycle per row.
    def cb(index, tiles, dtype=ttnn.bfloat16, grid=cores):
        page = 4096 if dtype == ttnn.float32 else 2048
        fmt = ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=grid, format_descriptors=[fmt])

    fp = ttnn.float32
    # Eight bytes per candidate plus histogram, output and prefix scratch.
    if batch in (4, 8) and index_mode in ("heads", "heads_filter"):
        groups = 1
    assert groups in (1, 4) and batch % groups == 0
    per_group = WORKERS // groups
    stripe = -(-(table.shape[-1] * block_size) // (32 * per_group)) * 32
    if index_mode is None:
        index_mode = "dual" if table.shape[-1] * block_size <= 65536 else "window"
        if block_size % 32:
            index_mode = "base"
    # Lowering shares the dual worker layout across distinct selectors.
    # Validate the requested selector as well as its lowered flags.
    requested_index_mode = index_mode
    ordinal = index_mode == "tp_ordinal"
    padded_bitmap = ordinal or index_mode == "tp_bitmap_pad"
    if padded_bitmap:
        assert batch == groups == 1 and block_size == 32 and table.shape[-1] <= 32800
        index_mode = "tp_bitmap"
    bitmap = index_mode in ("tp_bitmap", "tp_stream_bitmap")
    if bitmap:
        index_mode = "tp_digits" if index_mode == "tp_bitmap" else "tp_stream"
    stream = index_mode in ("all_stream", "tp_stream")
    if index_mode == "all_stream":
        index_mode = "all_digits"
    if index_mode == "tp_stream":
        # With TP_MINIMUM=65536 the local search needs at most
        # 1024 entries, the TP4 search divides pages again by 4
        # and the second pass holds only 128 pairs per worker.
        stripe = max(min(stripe, 1024), -(-stripe // 128) * 32)
        index_mode = "tp_digits"
    tp_digits = index_mode == "tp_digits"
    if tp_digits:
        index_mode = "all_digits"
    digits = index_mode in ("dual_digits", "group_digits", "tag_digits", "all_digits")
    tags = index_mode in ("dual_tags", "group_tags", "tag_digits", "all_digits")
    query_group = {"dual_query": 1, "dual_group": 8, "group_tags": 8, "group_digits": 8, "all_digits": 8}.get(
        index_mode
    )
    prefix = digits or tags or query_group is not None or index_mode == "dual_prefix"
    local_filter = prefix or index_mode == "dual_filter"
    if local_filter:
        assert batch == groups == 1 and block_size % 32 == 0
        index_mode = "tp_dual" if tp_digits else "dual"
    filtered = index_mode in ("tp_filter", "tp_filter_dual")
    if filtered:
        index_mode = "tp_dual" if index_mode == "tp_filter_dual" else "tp_shared"
    bins = index_mode == "heads_bins"
    if bins:
        assert batch == 16 and table.shape[-1] * block_size <= 1 << 30
        index_mode = "heads_filter"
    tagged = index_mode == "heads_tag"
    pair_heads = index_mode == "heads_pair"
    heads = index_mode in ("heads", "heads_filter") or tagged or pair_heads
    batch_filter = index_mode in ("heads_filter", "owners_filter") or tagged or pair_heads
    if index_mode == "owners_filter":
        index_mode = "owners"
    if heads:
        assert kv.shape[-1] == 512 and input_stride == 2304 and output_stride == 1024
        index_mode = "owners"
    dual = index_mode in ("dual", "owners", "tp_dual", "tp_both")
    paired = index_mode in ("tp_pair", "tp_both") or pair_heads
    if index_mode in ("tp_dual", "tp_pair", "tp_both"):
        index_mode = "tp_shared"
    assert index_mode in ("base", "packed", "window", "dual", "tp", "shared", "tp_shared", "owners")
    cbs = [
        cb(20, 8),
        cb(21, 32 if kv_pipeline & 1 else 16),
        cb(22, 8),
        cb(23, 16 * groups),
        cb(24, groups, fp),
        cb(25, 2, fp),
        cb(26, 1),
        cb(27, 1, fp),
        cb(28, 2, fp),
        cb(29, 1, fp),
        cb(30, 2),
        cb(31, groups),
        cb(32, 8 * groups),
        cb(33, 16 if heads else 8),
        cb(34, 1),
        cb(35, 2 if heads else 1),
        cb(36, 1),
        cb(37, 1 + (table_bytes + 2047) // 2048),
        cb(38, 4),
        cb(39, max(4 * prefetch_keys, 4 * tp_history, 16 if tagged or stream else 8 * key_wave)),
        cb(40, 4),
        cb(41, 4),
        cb(42, 4, fp),
        cb(43, 12 + (stripe * 8 + 2047) // 2048),
        cb(44, 1),
    ]
    cache_options = cache.configure(kv, cores, cbs, 16)
    if index_lead:
        assert batch == groups == 1 and norm is None and requested_index_mode == "all_digits"
        assert index_mode == "dual" and digits and tags and prefix and query_group == 8
        assert block_size == 32 and table.shape[-1] * block_size <= 131072 and kv.shape[-1] == 512
        assert direct is None and key_vc is None and not (prefetch_keys or scan_trial or cache.TILED_INDEX)
        assert len(projection_peers) == len(set(projection_peers)) == 24
        cache_options.extend([("NEMO_TABLE_RELAY", "1"), ("NEMO_DSA_W2_GATE", "1")])
    if scan_trial:
        assert block_size == 32 and kv.shape[-1] == 512 and not cache.TILED_INDEX
        assert table.shape[-1] * block_size <= 131072
        if batch == 1:
            assert scan_trial in range(1, 8) and requested_index_mode == "all_digits" and groups == 1
        else:
            assert scan_trial in (1, 4, 5) and requested_index_mode == "heads_bins" and batch == 16 and groups == 4
        if scan_trial & 1:
            cache_options.append(("NEMO_TABLE_RELAY", "1"))
        if scan_trial & 2:
            assert norm is None and len(projection_peers) == len(set(projection_peers)) == 24
            cache_options.append(("NEMO_DSA_W2_GATE", "1"))
    if kv_pipeline:
        assert kv_pipeline in range(1, 8) and bins and heads and batch == 16 and groups == 4
        assert kv.shape[-1] == 512 and block_size == 32
        cache_options.append(("NEMO_KV_PIPELINE", str(kv_pipeline)))
    if key_wave != 1:
        assert key_wave in (2, 4) and batch == groups == 1 and block_size == 32
        assert padded_bitmap and not (tagged or stream or cache.TILED_INDEX or prefetch_keys)
        cache_options.append(("NEMO_KEY_WAVE", str(key_wave)))
    if key_burst != 1:
        assert key_burst in (2, 4, 8) and batch == groups == 1 and block_size == 32 and tp_digits
        assert not (cache.TILED_INDEX or prefetch_keys or key_vc is not None)
        assert ik_cache.shape[-2] % block_size == 0
        cache_options.extend([("NEMO_KEY_BURST", str(key_burst)), ("NEMO_KEY_ROWS", str(ik_cache.shape[-2]))])
    if tp_balance:
        # Tuned for the X-parity layout with eight historical pages per worker.
        # The TP history checks below also enforce bitmap, tag and table bounds.
        assert tp_balance in (3, 4) and tp_history == 8 and key_network == 4 and key_vc is None
        cache_options.append(("NEMO_TP_BALANCE", str(tp_balance)))
    if tp_packets:
        assert requested_index_mode == "tp_bitmap_pad" and padded_bitmap and bitmap and tp_digits and prefix
        assert batch == groups == 1 and tp_packets in (1, 2)
        cache_options.append(("NEMO_TP_PACKETS", str(tp_packets)))
    if tp_history:
        assert requested_index_mode == "tp_bitmap_pad" and padded_bitmap and bitmap and tp_digits
        assert index_mode == "tp_shared" and dual and digits and query_group == 8
        assert batch == groups == 1 and block_size == 32 and not cache.TILED_INDEX
        assert not (prefetch_keys or stream or tagged or scan_trial)
        assert tp_history in (4, 8, 12, 16) and key_wave == key_burst == 1
        assert ik_cache.shape[-2] % 32 == 0
        cache_options.extend(
            [("NEMO_TP_HISTORY", "1"), ("NEMO_SINGLE_HISTORY", "1"), ("NEMO_PREFETCH_KEYS", str(tp_history))]
        )
    if prefetch_keys:
        if batch == 1:
            assert requested_index_mode == "all_digits" and not (stream or tp_digits or tagged)
            assert index_mode == "dual" and digits and query_group == 8
            assert groups == 1 and block_size == 32 and not cache.TILED_INDEX
            cache_options.append(("NEMO_SINGLE_HISTORY", "1"))
        else:
            assert bins and batch == 16 and groups == 4 and block_size == 32 and not cache.TILED_INDEX
        assert 0 < prefetch_keys <= 16
        cache_options.append(("NEMO_PREFETCH_KEYS", str(prefetch_keys)))
    if key_vc is not None or log_key_vc:
        assert batch == 1 and digits and query_group and not stream
        if log_key_vc:
            assert timing is not None
            cache_options.append(("NEMO_LOG_KEY_VC", "1"))
        if key_vc is not None:
            assert key_vc in range(6)
            cache_options.append(("NEMO_KEY_VC", str(key_vc)))
    if probability:
        assert batch == 1 and 1 <= probability <= 3
        cache_options.append(("NEMO_PROBABILITY", str(probability)))
    if cache.TILED_INDEX:
        assert block_size % 32 == 0
        cache_options.append(("TILED_INDEX_CACHE", "1"))
    exchange = None
    if padded_bitmap:
        assert tp_digits and bitmap and not stream
        cache_options.extend([("TP_BITMAP_PAD", "1"), ("TP_BITMAP", "1")])
        if ordinal:
            cache_options.append(("TP_ORDINAL", "1"))
    elif bitmap:
        assert tp_digits and table.shape[-1] * block_size <= 1048576
        cache_options.append(("TP_BITMAP", "1"))
    if digits:
        if cache.TILED_INDEX:
            assert tp_digits and (padded_bitmap or not (stream or bitmap))
            cache_options.append(("TILED_DIGITS", "1"))
        cache_options.append(("DIGIT_LOOKUP", "1"))
    if tags:
        if padded_bitmap:
            assert table.shape[-1] * block_size <= 1049600
        else:
            assert table.shape[-1] * block_size <= (1048576 if tp_digits else 131072)
        cache_options.append(("PHASE_TAGS", "1"))
        if histogram:
            assert 0 < histogram < 4
            cache_options.append(("HIST_SCHEDULE", str(histogram)))
    if query_group is not None:
        cache_options.append(("QUERY_GROUP", str(query_group)))
    if prefix and not tp_digits:
        semaphores.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, cores, 0) for i in (12, 13, 14))
    if prefix:
        cache_options.append(("ROW_PREFIX", "1"))
    if local_filter:
        cache_options.append(("LOCAL_RANGES", "1"))
    if filtered or batch_filter or local_filter:
        cache_options.append(("FILTER_INDEX", "1"))
    if batch_index:
        assert batch_index in range(1, 8) and bins and heads and batch == 16 and groups == 4
        assert norm is not None and not scan_trial and not cache.TILED_INDEX
        assert block_size == 32 and kv_pipeline == 7 and prefetch_keys == (12 if batch_index & 4 else 8)
        assert len(projection_peers) == len(set(projection_peers)) == 24
        if batch_index & 1:
            cache_options.append(("NEMO_BATCH_W2_GATE", "1"))
        if batch_index & 2:
            cache_options.append(("NEMO_BATCH_KEY_PREFETCH", "1"))
    if batch_return:
        assert batch_return in range(1, 16) and bins and heads and batch == 16 and groups == 4
        assert len(projection_peers) == len(set(projection_peers)) == 24 and norm is not None
        if batch_return & 1:
            cache_options.append(("NEMO_BATCH_DUPLEX", "1"))
    if batch_digits:
        assert requested_index_mode == "heads_bins" and batch_digits in (1, 2)
        assert heads and batch == 16 and groups == 4 and not cache.TILED_INDEX
        cache_options.extend([("NEMO_BATCH_DIGITS", str(batch_digits)), ("DIGIT_LOOKUP", "1")])
    if bins and histogram:
        assert requested_index_mode == "heads_bins" and histogram in range(1, 5)
        assert heads and batch == 16 and groups == 4 and table.shape[-1] * block_size <= 131072
        cache_options.extend([("NEMO_BATCH_TAGS", "1"), ("PHASE_TAGS", "1"), ("HIST_SCHEDULE", str(histogram - 1))])
    if bins:
        cache_options.append(("DSA_BIN_RANGES", "1"))
    if tagged or stream:
        cache_options.append(("TAGGED_INDEX", "1"))
    if paired:
        assert not cache.TILED_INDEX, "Paired scoring uses a separate tilization buffer"
        cache_options.append(("PAIR_SCORES", "1"))
    if timing is not None:
        assert (batch, groups, timing.shape[-2], timing.shape[-1]) in ((1, 1, 64, 16), (1, 1, 88, 16), (16, 4, 88, 16))
        cache_options.append(("INDEX_TIMING", "1"))
    if index_mode in ("shared", "tp_shared"):
        assert batch == 1 and groups == 1
        semaphores.append(ttnn.SemaphoreDescriptor(15, ttnn.CoreType.WORKER, cores, 0))
        cache_options.append(("SHARE_TABLE", "1"))
        index_mode = "tp" if index_mode == "tp_shared" else "window"
    owners = index_mode == "owners"
    if owners or index_mode == "tp":
        from .exchange import Exchange

        assert score_trace is None and available
        if owners:
            assert (batch == 16 and groups == 4) or (heads and batch in (4, 8) and groups == 1)
            index_mode = "dual"
        else:
            assert batch == 1 and groups == 1
        returns = [packed(boundary), q, y] if heads else []
        exchange = Exchange(mesh, available[0], peers, owners=owners, returns=returns, batch=batch, packets=tp_packets)
        if batch_return & 6:
            exchange.batch_return = batch_return & 6
            if batch_return & 4:
                exchange.returns = [*returns, *projection_peers[:16]]
        combined = cores.merge(exchange.cores)
        cbs.append(cb(49, 8 if heads else 2 if owners else 16, grid=combined))
        semaphores.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, combined, 0) for i in (12, 13, 14))
        cache_options.append(("OWNER_INDEX" if owners else "TP_INDEX", "1"))
    if heads:
        cache_options.append(("DSA_OWNER_HEADS", "1"))
    if chronological or (exchange is not None and not owners):
        cache_options.append(("CHRONOLOGICAL", "1"))
    if groups > 1:
        cache_options.append(("PARALLEL_USERS", "1"))
    if index_mode != "base":
        assert block_size % 32 == 0
        cache_options.append(("PACKED_INDEX", "1"))
    if index_mode in ("window", "dual", "tp"):
        cache_options.append(("WINDOW_INDEX", "1"))

    norm_args = [[] for _ in workers]
    if norm is not None:
        assert batch in (2, 4, 8, 16)
        params, rows, src, dst, readers = norm
        assert len(rows) == batch and len(readers) == 6
        for i in range(2 * batch):
            norm_args[i] = [params.buffer_address()]
            if i < batch:
                norm_args[i] += [rows[i], src, dst, *readers]
        lane_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers[: 2 * batch]])
        join_grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in workers[: 2 * batch + 1]])
        for i, n in enumerate((1, 3, 3, 3, 1, 3, 3, 1, 3), start=50):
            cbs.append(cb(i, n, fp if 54 <= i <= 57 else ttnn.bfloat16, lane_grid))
        semaphores.append(ttnn.SemaphoreDescriptor(15, ttnn.CoreType.WORKER, join_grid, 0))
        cache_options.append(("DSA_BATCH_NORM", "1"))

    if key_network:
        assert key_network in range(1, 8) and batch == groups == 1 and dual and tp_digits

    def group(core):
        # Keep the two dedicated data movers on complementary networks.
        # The network split keeps projection and peer order fixed.
        x, y = core.x, core.y
        if key_network == 1:
            return 0
        if key_network == 2:
            return (x + y) & 1
        if key_network == 3:
            return int((x + y) % 3 == 0)
        if key_network == 4:
            return x & 1
        if key_network == 5:
            return y & 1
        if key_network == 6:
            return int(x < 5)
        if key_network == 7:
            return int(x >= 5)
        return int(dual and (x + y) % 3 != 0)

    if wave_relay is not None:
        assert direct is None and batch == groups == 1 and norm is None and not scan_trial
        assert requested_index_mode in ("all_digits", "tp_bitmap_pad") and query_group == 8
        assert not (tagged or stream or cache.TILED_INDEX)
        # Same row-major spare order as batch_streams. Keep available[0]
        # for the optional exchange. Mover IDs are verified at relay bind.
        wave_cores = available[1:21]
        assert 10 <= len(wave_cores) <= 20
        wave_relay.wave_peers = tuple((c.x, c.y) for c in wave_cores)
        wave_xy = list(map(packed, wave_cores))
        region = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in wave_cores])
        # The index grid uses these semaphore IDs for its own histograms.
        # Only the disjoint relay grid receives the new increments.
        semaphores.extend(ttnn.SemaphoreDescriptor(i, ttnn.CoreType.WORKER, region, 0) for i in (8, 9))
        cache_options.append(("NEMO_DSA_WAVES", "1"))

    if direct is not None:
        assert batch == groups == 1 and norm is None and not scan_trial
        assert requested_index_mode in ("all_digits", "tp_bitmap_pad") and query_group == 8
        assert not (tagged or stream or cache.TILED_INDEX)
        stripes = direct.on_index([(c.x, c.y) for c in workers])
        cache_options.append(("NEMO_DSA_DIRECT_TILES", str(direct.direct[0])))

    read_rt = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
    write_rt = (ttnn.RuntimeArgs(), ttnn.RuntimeArgs())
    compute_rt = ttnn.RuntimeArgs()
    tensors = (pos, table, kv, ik_cache)
    for i, core in enumerate(workers):
        # Group-local routing with fixed runtime offsets for tensor addresses.
        start = i // per_group * per_group
        common = [packed(boundary), y, *peers[start:], *peers[:start]]
        read_rt[group(core)][core.x][core.y] = [
            i,
            *common,
            q,
            k,
            v,
            iq,
            ik,
            mix,
            *(a.buffer_address() for a in tensors),
            selected.buffer_address() if selected is not None else 0,
            exchange.xy if exchange else 0,
            *norm_args[i],
            # Workers 40..63 have no norm arguments. Use word 79
            # to release one weight reader each on projection sem 6.
            *([projection_peers[i - 40]] if batch_index & 1 and i >= 40 else []),
            *([projection_peers[i]] if scan_trial & 2 and i < 24 else []),
            # Reserve word 79 even on workers without a W2 peer. Relay XY follows it.
            *([projection_peers[i] if i < 24 else 0] if index_lead else []),
            *(stripes.get((core.x, core.y), [0] * 5) if direct is not None else []),
            *([wave_xy[i % len(wave_xy)]] if wave_relay is not None else []),
        ]
        write_rt[group(core)][core.x][core.y] = [
            i,
            *common,
            score_trace.buffer_address() if score_trace is not None else 0,
            exchange.xy if exchange else 0,
            *([timing.buffer_address()] if timing is not None else []),
        ]
        compute_rt[core.x][core.y] = [i]
    ct = [batch, block_size, pos_bytes, table_bytes, 2 * input_stride]
    for tensor in tensors:
        ct.extend(ttnn.TensorAccessorArgs(tensor).get_compile_time_args())

    if norm is not None:
        ct.extend(ttnn.TensorAccessorArgs(params).get_compile_time_args())

    def kernel(name, compile_args, runtime_args, config, grid=cores):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNELS / name),
            defines=cache_options,
            core_ranges=grid,
            compile_time_args=compile_args,
            runtime_args=runtime_args,
            config=config,
        )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
        bfp8_pack_precise=kv.shape[-1] == 272,
    )
    kernels = [kernel("compute.cpp", [batch], compute_rt, cfg)]
    write_ct = [
        batch,
        2 * output_stride,
        score_trace.shape[-2] if score_trace is not None else 0,
        *ttnn.TensorAccessorArgs(pos).get_compile_time_args(),
    ]
    for which in (0, 1):
        subset = [c for c in workers if group(c) == which]
        if not subset:
            continue
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in subset])
        dm = ttnn.DataMovementConfigDescriptor
        nocs = (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1)
        if dual:
            reader = dm(processor=ttnn.DataMovementProcessor.RISCV_1, noc=nocs[which])
            writer = dm(processor=ttnn.DataMovementProcessor.RISCV_0, noc=nocs[1 - which])
        else:
            reader = ttnn.ReaderConfigDescriptor()
            writer = ttnn.WriterConfigDescriptor()
        kernels.extend(
            [
                kernel("read.cpp", ct, read_rt[which], reader, grid),
                kernel("write.cpp", write_ct, write_rt[which], writer, grid),
            ]
        )
    return Fragment(
        peers[::per_group],
        cbs,
        kernels,
        semaphores,
        exchange,
        peers[: 2 * batch] if norm is not None else None,
        # Reserve available[0] even without the TP exchange. This keeps
        # the expert relays stable across the two index layouts.
        tuple((c.x, c.y) for c in available[1:]),
    )

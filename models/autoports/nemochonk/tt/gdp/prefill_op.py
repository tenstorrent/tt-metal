# SPDX-License-Identifier: Apache-2.0
"""Chunked GDP for a single causal prefill sequence across four ranks."""

import torch

import ttnn

from . import history as projection_history
from .op import BF16, FP32, HERE, source_rounding
from .prefill_cases import masks, solve_masks

# 64-byte records on DRAM. See the corresponding offsets in markers.hpp.
# 128 summary, 480 W1, 40 preparation, 60 scan reads, 36 scan writes.
PROFILE_ROWS = 744
STALL_ROWS = PROFILE_ROWS + 40
# Two processors on each of 32 helpers and 2 senders, 7 markers × 64 waves.
# Reserve another 4 × 32 timestamps for each of up to 40 W1 workers.
CADENCE_ROWS = STALL_ROWS + 68 * 28 + 40 * 8


def cadence(profile):
    return [("NEMO_GDP_CADENCE", str(STALL_ROWS))] if profile is not None and profile.shape[0] == CADENCE_ROWS else []


def constants(mesh):
    data = torch.cat((masks(), solve_masks())).reshape(10, 2, 16, 2, 16).transpose(2, 3).reshape(10, 1024)
    # The lower mask is already partitioned among pages 5..9. Reuse
    # page zero to fill masked-out decay positions in one local read.
    data[0].fill_(-1024)
    return ttnn.from_torch(
        data.contiguous(),
        device=mesh,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def core_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def cb(grid, ids, n, dtype=FP32):
    size = 4096 if dtype == FP32 else 2048
    return ttnn.CBDescriptor(
        total_size=n * size,
        core_ranges=grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size) for i in ids],
    )


def compute_config(exact):
    config = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    modes = [ttnn.UnpackToDestMode.Default] * 64
    for idx in exact:
        modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
    vector = getattr(ttnn, "VectorUnpackToDestMode", None) or getattr(
        ttnn._ttnn.program_descriptor, "VectorUnpackToDestMode", None
    )
    config.unpack_to_dest_mode = vector(modes) if vector else modes
    return config


def stage(
    mesh,
    packed,
    history,
    state,
    projected,
    result,
    mask,
    rows,
    groups=8,
    excluded=None,
    diagnostic=None,
    sync=None,
    workers=None,
    lane=0,
    start=0,
    metadata=None,
    snapshot_lane=None,
    profile=None,
    panels=False,
    local_gate=None,
    down_workers=None,
    batch_gate=False,
    remote_gate=0,
    round_sources=False,
    direct=False,
    cache_weights=False,
    overlap_prepare=False,
    reuse_tail=False,
    batch_masks=False,
    grouped_state=False,
    column_norm=False,
    pipeline_scan=False,
    packed_gdp=False,
    conv_sum=False,
    half_decay=False,
    active_prep=False,
    wide_gate=False,
    local_query_gate=False,
    fast_scatter=False,
):
    """Return kernels, CBs and semaphores. Optional sync connects upstream and downstream GEMMs.

    Per rank the row-major BF16 projected/result tensors have shapes
    [rows*6,784] and [rows*6,64]. History, state and packed weights follow
    the single-row decode layout. Use one invocation per contiguous sequence.
    """
    assert rows > 0 and groups >= 1 and lane >= 0 and start >= 0
    half_flags = projection_history.flags("prompt")
    if half_flags and sync is None:
        raise ValueError("Binary16 GDP history requires the matching fused W1 producer")
    if packed_gdp:
        assert rows in (512, 1024, 2048) and panels and metadata is not None and start == 0
        assert diagnostic is None and profile is None and sync is not None
    if batch_masks:
        assert direct and cache_weights and reuse_tail
    blocks = (rows + 7) // 8
    shape = mesh.compute_with_storage_grid_size()
    slots = [ttnn.CoreCoord(x, y) for y in range(shape.y) for x in range(shape.x)]
    if excluded is not None:
        slots = [c for c in slots if not excluded.contains(c)]
    groups = min(groups, blocks, 12, len(slots) // 6 - 1)
    assert groups >= 1
    # Use contiguous heads within each worker group.
    scans = slots[:6]
    if local_gate is not None:
        # Expose the distributed output owners to the downstream GEMM.
        local_gate.extend(scans)
    preparers = slots[6 : 6 + 6 * groups]
    edge_packets = sync is not None and sync.edge_packets
    if edge_packets or local_query_gate or fast_scatter:
        assert sync and sync.streaming and not sync.counters and not sync.w1_packets and not sync.head_ready
        assert rows == 4096 and groups == 5 and len(workers) == 38 and len(down_workers) == 32
        assert direct and cache_weights and pipeline_scan and overlap_prepare and active_prep
        assert batch_gate and local_gate is not None and diagnostic is None
        assert not packed_gdp and not remote_gate and not grouped_state
    if remote_gate:
        assert remote_gate in (1, 2) and rows == 4096 and groups == 5 and len(workers) == 38
        assert sync and sync.streaming and not sync.counters and len(down_workers) == 32
        assert batch_gate and direct and cache_weights and pipeline_scan and not packed_gdp
        assert local_gate is not None and diagnostic is None and not grouped_state
        gates = slots[6 + 6 * groups : 8 + 6 * groups]
        assert len(gates) == 2
        sync.gate_workers = gates
        sync.cores.setdefault(2, {}).update({(c.x, c.y): c for c in scans + gates})
        gg = core_set(gates)
    else:
        gates = []
    if sync is not None:
        sync.link("up", workers, "prepare", preparers, 0, panels)
        sync.link("scan", gates or scans, "down", down_workers or workers, 1, panels)
    pg = core_set(preparers)
    sg = core_set(scans)
    combined = core_set(scans + preparers + gates)
    if pipeline_scan:
        assert groups >= 3 and sync is not None and panels
    signals = (3, 4, 5, 7) if pipeline_scan else (3, 4)
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=combined, initial_value=0) for i in signals]
    cbs = [
        # With both caches the prep workers calculate
        # the remote slot from the scan worker's initial 48-tile CB52.
        # Mode 2 exposes the gate operands to a concurrent writer.
        cb(
            sg if direct and cache_weights else combined,
            [20, 21, 44] if remote_gate == 2 or local_query_gate else [20, 21],
            39 if pipeline_scan else 26,
        ),
        cb(pg, [22], 13),
        cb(pg, [23], 3, BF16),
        # The tap and projection inputs must unpack with matching exponents.
        # The history, direct ring and parameter staging buffers move bytes only.
        projection_history.storage(cb(pg, [24], 4, BF16)),
        projection_history.storage(cb(pg, [25], 11, BF16)),
        cb(pg, [26], 8),
        cb(pg, [27], 8),
        cb(pg, [28], 5, BF16),
        cb(pg, [29], 10, BF16),
        cb(pg, [30], 1, BF16),
        cb(pg, [31], 1),
        cb(pg, [32], 1),
        cb(pg, [33], 4),
        cb(pg, [34], 1 if batch_masks else 2),
        cb(pg, [40], 1),
        cb(pg, [35], 2),
        # In the two-tile variant, CB57 lets the writer read the same
        # values as CB36. It returns the two expanded final rows in CB58.
        cb(pg, [36, 57], 2) if reuse_tail else cb(pg, [36], 4),
        cb(pg, [37], 1 if reuse_tail else 2),
        cb(pg, [38], 5 if batch_masks else 1),
        cb(pg, [39], 1),
        cb(sg, [22, 23], 8),
        cb(sg, [24, 25], 16),
        cb(sg, [26], 8),
        cb(sg, [27], 2, BF16),
        cb(sg, [28, 45], 4) if remote_gate == 2 else cb(sg, [28, 45] if local_query_gate else [28], 2),
        cb(sg, [29], 1),
        cb(sg, [30], 1, BF16),
        cb(sg, [31], 1),
        cb(sg, [32], 4, BF16),
        cb(sg, [33], 4 if batch_gate and not local_query_gate else 2),
        cb(sg, [34], 3, BF16),
        cb(sg, [35], 7),
    ]

    if wide_gate:
        assert batch_gate and not remote_gate and sync is not None and len(down_workers) == 32
        assert rows % 64 == 0 and (sync.streaming or rows <= 512)
        # First on the scan workers. Its base matches the helpers' BF16 CB52.
        # Keep the same page count and the same wrap and credit protocol.
        depth = 16 if sync.streaming else rows // 32
        cbs.insert(0, cb(sg, [52], 3 * depth))
    if reuse_tail:
        cbs.append(cb(pg, [58], 2))
    if direct:
        assert sync is not None and panels and local_gate is not None and groups >= 5
        assert len(workers) in (32, 38)
        # One local ring per head and producer group. Its base coincides
        # with the W1 workers' first CB (52). Eight 64-row panels plus
        # the convolution halo require at least 65 chunks of eight rows.
        sync.direct_groups = groups
        if sync.head_ready:
            # Each preparation worker receives slot 0 from the up -> prepare
            # edge. Slots 1, 2 and 6 hold the remaining panel counts.
            assert groups == 5 and len(workers) == 38 and rows <= 4096
            for slot in (1, 2, 6):
                sync.cores.setdefault(slot, {}).update({(c.x, c.y): c for c in preparers})
        chunks = 70 if cache_weights else 80
        if sync.w1_packets:
            assert cache_weights and groups == 5 and len(workers) == 38 and reuse_tail and not batch_masks
            # 65 chunks distributed evenly across five workers. The first
            # and last stripes can also carry part of an adjacent head.
            size = 13 * 7 * 2048
        else:
            size = ((chunks + groups - 1) // groups) * 8 * 1568
        retained = 144 if cache_weights else 0
        cbs.insert(0, cb(pg, [56], retained + (size + 2047) // 2048, BF16))
    if cache_weights:
        assert sync is not None and local_gate is not None and len(workers) in (32, 38, 40)
        assert len(preparers) >= (32 if len(workers) == 32 else 24)
        # CB56 is first on this grid, at the same address as the W1
        # workers' CB52. Only the matching W1 reader accesses its range.
        if not direct:
            cbs.insert(0, cb(pg, [56], 144, BF16))
        available = preparers.copy()
        for i, worker in enumerate(workers):
            # When five workers read a bank, only its last three readers
            # use remote storage. Earlier readers stream directly.
            if len(workers) > 32 and i % 5 < 2:
                sync.weight_cache.append(worker)
                continue
            pick = min(
                range(len(available)), key=lambda i: abs(available[i].x - worker.x) + abs(available[i].y - worker.y)
            )
            sync.weight_cache.append(available.pop(pick))
    if remote_gate:
        # Each spare core consumes three heads in page-major order.
        # Slot 43 starts immediately after the shared 48-tile CB52.
        cbs.extend(
            [
                cb(gg, [43], 8 * 3 * 2 * remote_gate),
                cb(gg, [27], 6, BF16),
                cb(gg, [29], 1),
                cb(gg, [30], 1, BF16),
                cb(gg, [31], 1),
                cb(gg, [32], 4, BF16),
                cb(gg, [33], 2),
            ]
        )
    if batch_gate:
        assert diagnostic is None and local_gate is not None and panels
        if not remote_gate:
            # The BRISC can compact both query operands into four tiles,
            # leaving one pair instead of two for their gated product.
            cbs.append(cb(sg, [43], 4 if local_query_gate else 2))
    if metadata is not None:
        assert tuple(metadata.shape) == (1, 32) and metadata.dtype == ttnn.int32
        if profile is not None:
            # Metadata is local to each worker. Keep the final allocations
            # separate so scan timestamps fit beneath the preparation high-water mark.
            cbs.extend((cb(pg, [41], 1, BF16), cb(sg, [41], 1, BF16), cb(sg, [42], 1, BF16)))
        else:
            cbs.extend((cb(combined, [41], 1, BF16), cb(sg, [42], 1, BF16)))
        lane = metadata.buffer_address()

    scan_detail = profile is not None and profile.shape[0] >= PROFILE_ROWS and rows in (2048, 4096) and panels
    prepare_detail = scan_detail and (len(workers), groups) in ((32, 6), (38, 5))
    if prepare_detail:
        cbs.append(cb(pg, [51], 1, BF16))
    if scan_detail:
        assert len(workers) <= 40
        cbs.append(cb(sg, [55], 1, BF16))
    if profile is not None:
        cbs.append(cb(sg, [51], 1, BF16))

    if snapshot_lane is not None:
        assert snapshot_lane == 16 and metadata is not None and not packed_gdp and diagnostic is None
        # A single logical scan in the whole physical trace. A split
        # into windows must not publish an older chunk into the lane.
        assert start == 0 and rows in (128, 512, 1024, 2048, 4096)

    pack_round = source_rounding("prompt", round_sources)

    def kernel(name, config, tensors, extra):
        is_prep = name.startswith("prepare")
        cta = [groups]
        for t in tensors:
            cta.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for i, c in enumerate(preparers if is_prep else scans):
            values = [*(t.buffer_address() for t in tensors), *extra(i % 6, i // 6)]
            if sync is not None and name in ("prepare_read", "scan_write"):
                tag = "prepare" if is_prep else "scan"
                if remote_gate and not is_prep:
                    x, y = xy(gates[i // 3])
                    values.append((x << 16) | y)
                else:
                    values.extend(sync(c, tag))
                if direct and is_prep:
                    # The preceding chunk ended at a different worker.
                    x, y = xy(preparers[i - 6])
                    values.append((x << 16) | y)
            rt[c.x][c.y] = values
        flags = [("FUSED_PROJ", "1")] if sync is not None else []
        if name in ("prepare", "prepare_read"):
            flags.extend(half_flags)
        if remote_gate and not is_prep:
            flags.append(("NEMO_REMOTE_GATE", str(remote_gate)))
        if edge_packets and name == "prepare_read":
            flags.append(("NEMO_W1_EDGES", "1"))
        if fast_scatter and name == "prepare_read":
            flags.append(("NEMO_QKV_SCATTER", "1"))
        if local_query_gate and not is_prep:
            flags.append(("NEMO_LOCAL_QUERY_GATE", "1"))
        if metadata is not None and name in ("prepare_read", "scan_read", "scan_write"):
            flags.append(("DYNAMIC_PROMPT", "1"))
        if snapshot_lane is not None and name in ("prepare_read", "scan_write", "scan"):
            flags.append(("NEMO_PAGE_CARRY", str(snapshot_lane)))
        if packed_gdp and name in ("prepare_read", "scan_read", "scan_write", "scan"):
            flags.append(("NEMO_PACK_ROWS", "128"))
        if panels and name in ("prepare_read", "scan_write"):
            flags.append(("NEMO_GDP_PANELS", "1"))
        if direct and name == "prepare_read":
            flags.append(("NEMO_DIRECT_W1", str(groups)))
            if sync.w1_packets:
                flags.append(("NEMO_W1_PACKETS", "1"))
            if sync.head_ready:
                flags.append(("NEMO_HEAD_READY", "1"))
                if sync.wave_heads:
                    flags.append(("NEMO_WAVE_HEAD", "1"))
        if direct and cache_weights and name in ("prepare_read", "prepare_write"):
            flags.append(("NEMO_DIRECT_CACHE", "1"))
        if local_gate is not None and name == "scan_write":
            flags.append(("NEMO_L1_GATE", "1"))
        if prepare_detail and name in ("prepare_read", "prepare_write"):
            flags.append(("NEMO_PROFILE", str(profile.buffer_address())))
        if pipeline_scan and name in ("prepare_write", "scan_read"):
            flags.append(("NEMO_PIPELINE_SCAN", "1"))
        if reuse_tail and is_prep:
            flags.append(("NEMO_REUSE_TAIL", "1"))
        if overlap_prepare and name in ("prepare", "prepare_read"):
            flags.append(("NEMO_OVERLAP_PREPARE", "1"))
        if half_decay and name in ("prepare_read", "prepare"):
            assert reuse_tail
            flags.append(("NEMO_HALF_DECAY", "1"))
        if conv_sum and name == "prepare":
            flags.append(("NEMO_CONV_SUM", "1"))
        if sync is not None and sync.short_w2 and name == "scan_write":
            assert rows == 128 and batch_gate and panels and local_gate is not None
            assert not remote_gate and not packed_gdp and sync.counters == 1 and len(down_workers) == 32
            flags.append(("NEMO_SHORT_W2", "1"))
        if active_prep and name == "prepare":
            if sync is not None and sync.short_w2:
                assert rows == 128 and direct and conv_sum and half_decay and reuse_tail and not round_sources
            else:
                assert rows == 4096 and direct and conv_sum and half_decay and reuse_tail and not round_sources
            flags.append(("NEMO_ACTIVE_PREP", "1"))
        if batch_masks and name == "prepare":
            flags.append(("NEMO_BATCH_MASKS", "1"))
        if round_sources and name == "prepare":
            flags.append(("NEMO_ROUND_SOURCES", "1"))
        if wide_gate and name in ("scan", "prepare_write"):
            flags.append(("NEMO_GDP_WIDE_GATE", "1"))
        if name in ("prepare", "scan"):
            flags.extend(pack_round)
        if grouped_state and name == "scan":
            flags.append(("NEMO_GROUPED_STATE", "1"))
        if column_norm and name in ("prepare", "scan"):
            flags.append(("NEMO_COLUMN_NORM", "1"))
        if batch_gate and not is_prep:
            flags.append(("NEMO_BATCH_GATE", "1"))
        if profile is not None and (name == "scan_write" or (scan_detail and name == "scan_read")):
            flags.append(("NEMO_PROFILE", str(profile.buffer_address())))
            if scan_detail:
                flags.append(("NEMO_SCAN_DETAIL", str(rows // 128)))
                if name == "scan_read":
                    flags.append(("NEMO_TIMED_READER", "1"))
        return ttnn.KernelDescriptor(
            kernel_source=str(HERE / "prefill" / (name + ".cpp")),
            core_ranges=pg if is_prep else sg,
            compile_time_args=cta,
            runtime_args=rt,
            config=config,
            defines=flags,
        )

    def xy(core):
        p = mesh.worker_core_from_logical_core(core)
        return [p.x, p.y]

    def peers(h, group):
        result = [h, blocks, lane, start]
        for c in preparers[h::6]:
            x, y = xy(c)
            result.append(x << 16 | y)
        return result

    scan_config = compute_config([21, 23, 25])
    scan_config.dst_full_sync_en = grouped_state
    kernels = [
        kernel(
            "prepare_read",
            ttnn.ReaderConfigDescriptor(),
            [packed, history, projected, mask],
            lambda h, g: [h, g, rows, lane, start],
        ),
        kernel(
            "prepare",
            compute_config([36, 58] if reuse_tail else [36]),
            [],
            lambda h, g: [(blocks + groups - 1 - g) // groups],
        ),
        kernel(
            "prepare_write",
            ttnn.WriterConfigDescriptor(),
            [state],
            lambda h, g: [g, blocks, *xy(scans[h]), h, diagnostic.buffer_address() if diagnostic is not None else 0],
        ),
        kernel("scan_read", ttnn.ReaderConfigDescriptor(), [packed, state], peers),
        kernel("scan", scan_config, [], lambda h, g: [blocks, int(diagnostic is not None)]),
        kernel(
            "scan_write",
            ttnn.WriterConfigDescriptor(),
            [state, history, projected, result],
            lambda h, g: [h, rows, diagnostic.buffer_address() if diagnostic is not None else 0, lane, start],
        ),
    ]
    if remote_gate:
        flags = [("NEMO_REMOTE_GATE", str(remote_gate)), ("NEMO_GATE_WORKER", "1")]
        if column_norm:
            flags.append(("NEMO_COLUMN_NORM", "1"))
        read, write = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(gates):
            read[c.x][c.y] = [packed.buffer_address(), 3 * i, rows // 32]
            owners = []
            for peer in scans[3 * i : 3 * (i + 1)]:
                x, y = xy(peer)
                owners.append((x << 16) | y)
            write[c.x][c.y] = [*owners, *sync(c, "scan")]
        kernels.extend(
            [
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "prefill/gate_read.cpp"),
                    core_ranges=gg,
                    compile_time_args=ttnn.TensorAccessorArgs(packed).get_compile_time_args(),
                    runtime_args=read,
                    defines=flags,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "prefill/scan.cpp"),
                    core_ranges=gg,
                    compile_time_args=[],
                    runtime_args=read,
                    defines=flags + pack_round,
                    config=compute_config([]),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(HERE / "prefill/gate_write.cpp"),
                    core_ranges=gg,
                    compile_time_args=[],
                    runtime_args=write,
                    defines=flags + [("NEMO_GDP_PANELS", "1")],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ]
        )
    return kernels, cbs, sems

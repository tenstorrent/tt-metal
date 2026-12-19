# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Row-indexed combine fused with a ring reduce-scatter of its output, as a ttnn.generic_op mesh op (gpt-oss's
long-prompt routed prefill, prefill_routed.py with URX_FUSE_RS_MIN).

One program per device runs two things at once:
  * a ring reduce-scatter (scatter on rows, ring of 4) of the combine output: the reader / writer / reduction kernels
    of ttnn.experimental.reduce_scatter_minimal_async (kernels/rs_ring_*.cpp, copied), its workers reaching the
    fabric through one fabric mux V2 core per (link, direction), as that op sets them up for this size;
  * the row-indexed combine (op.py's computation, kernels/fc_combine_*.cpp) on every core the reduce-scatter does not
    use. The combine produces this device's four row slices in the order the ring reads them (my + 2, my + 1, my + 3,
    my) and, after each slice, every combine core adds 1 to that slice's semaphore on every reduce-scatter reader core.
    The reader (rs_ring_reader.cpp under FC_SLICE_WAIT) waits for a slice's semaphore to reach the combine core count
    before it reads the slice, so the reduce-scatter of slice k overlaps the combine of slices k + 1...

The host side mirrors ttnn's C++ for the one configuration gpt-oss uses (and asserts it): the program setup of
reduce_scatter_minimal_async_program.cpp (build_ring_reduce_scatter_minimal_async_program_descriptor: tiled
intermediate, dim 2, B = C = 1, fused-op receiver), the worker-count and core choice of reduce_scatter_program_utils.cpp
and ccl_common.cpp, the fabric mux V2 memory map of tt_metal/fabric/fabric_mux_v2_config.cpp (program-local L1), and a
1D fabric. The mux kernel itself is tt_metal's (tt_metal/fabric/impl/kernels/tt_fabric_mux_v2.cpp), used unchanged.

Caching follows op.py: an entry per shape key holds the program structure and the reduce-scatter's four global
semaphores; the mesh program is rebuilt only for a new set of buffer addresses (they are runtime args), and every
device program carries a custom_program_hash, so generic_op hits its program cache.
"""

from pathlib import Path
from types import SimpleNamespace

import ttnn

from ... import topo as _topo
from .op import (
    BF16_BYTES,
    C0_BATCH_BUDGET_BYTES,
    C1_BATCH_BUDGET_BYTES,
    CB_COMBINE,
    CB_DISPATCH_TABLE,
    CB_INDICES,
    CB_OUTPUT,
    CB_ROW_INDEX,
    CB_ROWMAJOR,
    CB_WEIGHT_PAGES,
    CB_WEIGHTS,
    COMPUTE_KERNEL,
    TILE_BYTES_BF16,
    TILE_ELEMS,
    TILE_WIDTH,
    TOKENS_PER_CHUNK,
    UINT32_MAX,
    _accessor,
    _key,
    _validate,
)

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
FC_READER = str(KERNEL_DIR / "fc_combine_reader.cpp")
FC_WRITER = str(KERNEL_DIR / "fc_combine_writer.cpp")
RS_READER = str(KERNEL_DIR / "rs_ring_reader.cpp")
RS_WRITER = str(KERNEL_DIR / "rs_ring_writer.cpp")
RS_REDUCTION = str(KERNEL_DIR / "rs_ring_reduction.cpp")
MUX_KERNEL = "tt_metal/fabric/impl/kernels/tt_fabric_mux_v2.cpp"

RING = 4
NUM_SEMAPHORES = 16  # per core (tt::tt_metal::NUM_SEMAPHORES)
DIRECTIONS = 2

# fabric_mux_v2_config.cpp constants and struct sizes (hostdevcommon/fabric_mux_v2_common.h, fabric_edm_types.hpp)
L1_ALIGN = 16  # hal L1 alignment (Wormhole and Blackhole)
MUX_TRID_RING_CAPACITY = 16  # FabricMuxV2Config::kTridRingCapacity
MUX_FORWARDER_BURST = 8  # kForwarderServiceBurstSize
MUX_CONN_INFO_BYTES = 64  # sizeof(EDMChannelWorkerLocationInfo)
MUX_RING_BYTES = 8 + 4 * MUX_TRID_RING_CAPACITY  # SharedTridRingHeader + capacity x SharedTridRingEntry
MUX_CONTROL_BYTES = 12  # sizeof(FabricMuxV2SharedControlBlock)

# reduce_scatter_default_workers (Ring): bytes moved per link above which 8 / 4 workers per direction pay off
RING_HIGH_BYTES = {"blackhole": 1.0 * 1024 * 1024, "wormhole_b0": 50.0 * 1024 * 1024}
RING_LOW_BYTES = 1.0 * 1024 * 1024

# key -> SimpleNamespace(sems, descs: {buffer addresses -> MeshProgramDescriptor})
_PROGRAMS = {}
_DESCS_PER_PROGRAM = 8


def _align(v, a=L1_ALIGN):
    return -(-v // a) * a


def _cores(crs):
    return [(c.x, c.y) for c in ttnn.corerange_to_cores(crs, row_wise=True)]


def _crs(cores):
    """CoreRangeSet of logical cores, one range per run of consecutive x in a row."""
    rows = {}
    for x, y in cores:
        rows.setdefault(y, []).append(x)
    ranges = []
    for y in sorted(rows):
        xs = sorted(rows[y])
        start = prev = xs[0]
        for x in xs[1:] + [None]:
            if x is not None and x == prev + 1:
                prev = x
                continue
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(start, y), ttnn.CoreCoord(prev, y)))
            if x is not None:
                start = prev = x
    return ttnn.CoreRangeSet(ranges)


def _add_semaphore(desc, cores):
    """ccl_op_fusion.cpp add_semaphore_descriptor: the lowest id free on every core of `cores` (a list of (x, y))."""
    want = set(cores)
    used = set()
    for s in desc.semaphores:
        if s.core_type == ttnn.CoreType.WORKER and want & set(_cores(s.core_ranges)):
            used.add(s.id)
    sid = next(i for i in range(NUM_SEMAPHORES) if i not in used)
    desc.semaphores = list(desc.semaphores) + [ttnn.SemaphoreDescriptor(sid, ttnn.CoreType.WORKER, _crs(cores), 0)]
    return sid


def _named(d):
    return sorted(d.items())


def _mux_map(num_channels, channel_bytes):
    """FabricMuxV2Config's L1 memory map at base 0 (program-local L1: addresses are offsets into the map)."""
    a = 0
    status = a
    a = _align(a + L1_ALIGN)
    conn_info = a
    a = _align(a + MUX_CONN_INFO_BYTES * num_channels)
    handshake = a
    a = _align(a + L1_ALIGN * num_channels)
    ring = a
    a = _align(a + MUX_RING_BYTES)
    channels = a
    a = _align(a + channel_bytes * num_channels)  # one buffer per channel
    control = a
    a = _align(a + MUX_CONTROL_BYTES)
    scratch = a
    a = a + L1_ALIGN * num_channels
    return SimpleNamespace(
        status=status,
        conn_info=conn_info,
        handshake=handshake,
        ring=ring,
        channels=channels,
        control=control,
        scratch=scratch,
        end=a,
        num_channels=num_channels,
        channel_bytes=channel_bytes,
    )


def post_combine_reduce_rs(
    combine_output,
    weights,
    indices,
    expert_dispatch_table,
    combine_row_index,
    skip_row=UINT32_MAX,
    cluster_axis=1,
    num_links=2,
    chunks_per_sync=128,
    output_memory_config=None,
):
    """The row-indexed combine of op.post_combine_reduce (expert_dim 1: combine_output a [rows, emb] table,
    combine_row_index [tokens, top_k]) followed by a ring reduce-scatter over mesh axis `cluster_axis` on rows.
    Returns the reduce-scattered [1, 1, tokens / 4, emb] bf16 TILE tensor in output_memory_config (DRAM default);
    device d holds rows [d * tokens / 4, (d + 1) * tokens / 4) of the sum over the ring."""
    if output_memory_config is None:
        output_memory_config = ttnn.DRAM_MEMORY_CONFIG
    mesh = combine_output.device()
    assert tuple(mesh.shape)[cluster_axis] == RING, f"fused reduce-scatter: a ring of {RING}, mesh {tuple(mesh.shape)}"
    expert_dim = 1
    key = _key(
        mesh,
        combine_output,
        weights,
        indices,
        expert_dispatch_table,
        combine_row_index,
        expert_dim,
        skip_row,
        ttnn.DRAM_MEMORY_CONFIG,
    ) + (cluster_axis, num_links, chunks_per_sync, output_memory_config.buffer_type, output_memory_config.memory_layout)
    combine_shape = list(combine_row_index.shape) + [combine_output.padded_shape[-1]]
    S, H = combine_shape[0], combine_shape[-1]
    assert len(combine_shape) == 3 and S % (TOKENS_PER_CHUNK * RING) == 0, f"tokens {S} must be a multiple of 128"

    def empty(rows, mem):
        return ttnn.empty([1, 1, rows, H], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem)

    rs_input = empty(S, ttnn.DRAM_MEMORY_CONFIG)  # the combine output
    rs_interm = empty(S, ttnn.DRAM_MEMORY_CONFIG)
    rs_output = empty(S // RING, output_memory_config)

    entry = _PROGRAMS.get(key)
    if entry is None:
        _validate(
            combine_output,
            weights,
            indices,
            expert_dispatch_table,
            combine_row_index,
            combine_shape,
            expert_dim,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        fabric = str(ttnn.get_fabric_config())
        assert "1D" in fabric, f"fused reduce-scatter: 1D fabric only, got {fabric}"
        assert not _topo.LINE, "fused reduce-scatter: ring groups only (GPT_OSS_LINE=1 has no wrap link)"
        grid = mesh.compute_with_storage_grid_size()
        all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        # ttnn.reduce_scatter's workload semaphores: 3 op semaphores and 1 barrier, on every worker core
        sems = [ttnn.create_global_semaphore(mesh, all_cores, 0) for _ in range(4)]
        ttnn.synchronize_device(mesh)
        entry = SimpleNamespace(sems=sems, descs={})
        _PROGRAMS[key] = entry

    tensors = (
        combine_output,
        weights,
        indices,
        expert_dispatch_table,
        combine_row_index,
        rs_input,
        rs_interm,
        rs_output,
    )
    addrs = tuple(t.buffer_address() for t in tensors)
    mesh_program = entry.descs.get(addrs)
    if mesh_program is None:
        mesh_program = ttnn.MeshProgramDescriptor()
        for coord in [ttnn.MeshCoordinate(r, c) for r in range(mesh.shape[0]) for c in range(mesh.shape[1])]:
            desc = _program(
                mesh,
                coord,
                cluster_axis,
                num_links,
                chunks_per_sync,
                entry.sems,
                combine_output,
                weights,
                indices,
                expert_dispatch_table,
                combine_row_index,
                skip_row,
                rs_input,
                rs_interm,
                rs_output,
                combine_shape,
            )
            desc.custom_program_hash = hash(
                ("models.demos.gpt_oss.combine.fused_rs", repr(key), coord[0], coord[1])
            ) & ((1 << 64) - 1)
            mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = desc
        if len(entry.descs) >= _DESCS_PER_PROGRAM:
            entry.descs.pop(next(iter(entry.descs)))
        entry.descs[addrs] = mesh_program
    ttnn.generic_op(list(tensors), mesh_program)
    ttnn.deallocate(rs_input)
    ttnn.deallocate(rs_interm)
    return rs_output


def _neighbor(coord, axis, step):
    r, c = coord[0], coord[1]
    if axis == 1:
        c = (c + step) % RING
    else:
        r = (r + step) % RING
    return ttnn.MeshCoordinate(r, c)


def _program(
    mesh,
    coord,
    axis,
    num_links,
    cps,
    sems,
    combine,
    weights,
    indices,
    table,
    row_index,
    skip_row,
    rs_input,
    rs_interm,
    rs_output,
    combine_shape,
):
    """One device's program: build_ring_reduce_scatter_minimal_async_program_descriptor for this configuration, then
    the combine on the remaining cores."""
    desc = ttnn.ProgramDescriptor()
    grid = mesh.compute_with_storage_grid_size()
    my = coord[axis]
    fwd, bwd = _neighbor(coord, axis, 1), _neighbor(coord, axis, -1)
    S, H = combine_shape[0], combine_shape[-1]

    # ---- reduce-scatter: sizes (bf16 TILE interleaved [1, 1, S, H], dim 2 -> normalized dim 2, B = C = 1)
    page = TILE_BYTES_BF16
    Ht, Wt = S // 32, H // 32
    in_pages = Ht * Wt
    out_pages = in_pages // RING
    slice_Ht = Ht // RING
    payload = int(ttnn.get_tt_fabric_max_payload_size_bytes())
    tiles_per_packet = min(4, payload // page)
    tile_granularity = min(4 * tiles_per_packet, 8)  # fp32_dest_acc_en off: 8 dst tiles
    chunks_per_channel = -(-out_pages // tile_granularity)

    # reduce_scatter_default_workers (Ring), then reduce_scatter_core_count_per_link with one mux core per direction
    arch = "blackhole" if "BLACKHOLE" in str(mesh.arch()).upper() else "wormhole_b0"
    per_link = S * H * BF16_BYTES * (RING - 1) / RING / num_links / 2
    if per_link > RING_HIGH_BYTES[arch]:
        candidates = (8, 4, 2, 1)
    elif per_link < RING_LOW_BYTES:
        candidates = (2, 1)
    else:
        candidates = (4, 2, 1)
    W = next(w for w in candidates if grid.x * grid.y >= num_links * DIRECTIONS * (1 + w))
    assert W > 1, "fused reduce-scatter: one worker per direction (no fabric mux) is not ported"
    per_link_cores = DIRECTIONS * (1 + W)

    # choose_worker_cores: the first num_links * per_link_cores worker cores, row-major
    chosen = [(x, y) for y in range(grid.y) for x in range(grid.x)][: num_links * per_link_cores]
    all_cores = _cores(_crs(chosen))
    mux_cores, worker_cores = [], []
    i = 0
    for _ in range(num_links):
        for _ in range(DIRECTIONS):
            mux_cores.append(all_cores[i])
            worker_cores += all_cores[i + 1 : i + 1 + W]
            i += 1 + W
    worker_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in worker_cores])
    mux_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in mux_cores])

    cbs = []
    for cb_index in range(5):  # input, interm, interm2, reader output, compute output
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * tile_granularity * page,
                core_ranges=worker_set,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=cb_index, data_format=ttnn.bfloat16, page_size=page)
                ],
            )
        )
    desc.cbs = cbs

    # fused-op receiver (ReduceScatterFusedOpSignaler::init_reduce_scatter): a semaphore on every worker core
    recv_sem = _add_semaphore(desc, worker_cores)
    receivers_noc = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in _cores(worker_set)]

    # fabric mux V2 in program-local L1 (place_in_program_local_l1): a map-sized CB and a base-address semaphore
    channel_bytes = int(ttnn.get_tt_fabric_packet_header_size_bytes()) + payload
    assert channel_bytes % L1_ALIGN == 0, f"mux channel buffer size {channel_bytes} must be L1-aligned"
    mmap = _mux_map(W, channel_bytes)
    mux_cb = 0  # lowest CB index free on the mux cores (none used there)
    mux_base_sem = _add_semaphore(desc, mux_cores)
    desc.cbs = list(desc.cbs) + [
        ttnn.CBDescriptor(
            total_size=mmap.end,
            core_ranges=mux_set,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=mux_cb, data_format=ttnn.uint32, page_size=mmap.end)
            ],
        )
    ]
    mux_named = {
        "fabric_mux_v2_num_buffers_per_channel": 1,
        "fabric_mux_v2_num_channels": W,
        "fabric_mux_v2_mux_status_address": mmap.status,
        "fabric_mux_v2_channel_region_base_address": mmap.channels,
        "fabric_mux_v2_connection_info_region_base_address": mmap.conn_info,
        "fabric_mux_v2_connection_handshake_region_base_address": mmap.handshake,
        "fabric_mux_v2_shared_ring_region_base_address": mmap.ring,
        "fabric_mux_v2_shared_trid_ring_capacity": MUX_TRID_RING_CAPACITY,
        "fabric_mux_v2_shared_control_region_base_address": mmap.control,
        "fabric_mux_v2_credit_notify_scratch_region_base_address": mmap.scratch,
        "fabric_mux_v2_channel_buffer_size_bytes": channel_bytes,
        "fabric_mux_v2_per_channel_scalar_region_stride_bytes": L1_ALIGN,
        "fabric_mux_v2_forwarder_service_burst_size": MUX_FORWARDER_BURST,
        "fabric_mux_v2_in_program_local_l1": 1,
        "fabric_mux_v2_program_local_l1_cb_index": mux_cb,
        "fabric_mux_v2_l1_base_semaphore_id": mux_base_sem,
    }

    # kernels
    common_named = {
        "my_chip_id": my,
        "ring_size": RING,
        "tile_granularity": tile_granularity,
        "page_size": page,
        "input_batch_num_pages": in_pages,
        "output_batch_num_pages": out_pages,
        "input_channel_num_pages": in_pages,
        "output_channel_num_pages": out_pages,
        "input_tensor_B": 1,
        "input_tensor_Wt": Wt,
        "slice_C": 1,
        "slice_Ht": slice_Ht,
        "slice_Wt": Wt,
        "dim": 2,
        "fuse_op": 1,
        "contiguous_interm": 0,
        "chunks_per_channel": chunks_per_channel,
    }
    reader_named = dict(common_named, cb_input_id=0, cb_interm_id=1, cb_interm2_id=2, cb_reader_output_id=3)
    writer_named = dict(
        common_named,
        cb_compute_output_id=4,
        cb_reader_output_id=3,
        num_tiles_to_write_per_packet=tiles_per_packet,
        interm_tiles_per_packet=payload // page,
    )
    compute_named = {
        "cb_input_id": 0,
        "cb_interm_id": 1,
        "cb_interm2_id": 2,
        "cb_compute_output_id": 4,
        "tile_granularity": tile_granularity,
        "ring_size": RING,
        "input_tensor_B": 1,
        "slice_C": 1,
        "fuse_op": 1,
    }
    # 1D fabric routing args: unicast (dst mesh unused, 1 hop), mcast (start 1 hop, ring - 1 hops), each direction
    routing = [0, 1] + [1, RING - 1, 0, 0, 0, 0]
    reader_ct = _accessor(rs_input) + _accessor(rs_interm) + _accessor(rs_output) + _accessor(rs_output)
    writer_ct = routing + routing + _accessor(rs_interm) + _accessor(rs_output) + _accessor(rs_output)

    reader_rt, writer_rt, compute_rt, mux_kernels = [], [], [], []
    src = mesh.get_fabric_node_id(coord)
    w_iter = iter(worker_cores)
    for link in range(num_links):
        for d in range(DIRECTIONS):
            mux = mux_cores[link * DIRECTIONS + d]
            mux_noc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*mux))
            # add_fabric_mux_v2_to_program: forwarder (RISCV_0) with the fabric connection toward this direction's
            # neighbour, manager (RISCV_1); two mux-local semaphores
            fwd_rt = ttnn.setup_fabric_connection(
                mesh_device=mesh,
                src_fabric_node_id=src,
                dst_fabric_node_id=mesh.get_fabric_node_id(fwd if d else bwd),
                link_idx=link,
                program_descriptor=desc,
                worker_core=ttnn.CoreCoord(*mux),
            )
            named = dict(mux_named)
            named["fabric_mux_v2_forwarder_ready_sem_id"] = _add_semaphore(desc, [mux])
            named["fabric_mux_v2_manager_init_done_sem_id"] = _add_semaphore(desc, [mux])
            mux_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*mux), ttnn.CoreCoord(*mux))])
            O3 = ttnn._ttnn.operations.experimental.fabric_mux.KernelBuildOptLevel.O3
            for proc, noc, rt in (
                (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default, [(ttnn.CoreCoord(*mux), list(fwd_rt))]),
                (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default, []),
            ):
                mux_kernels.append(
                    ttnn.KernelDescriptor(
                        kernel_source=MUX_KERNEL,
                        core_ranges=mux_crs,
                        named_compile_time_args=_named(named),
                        runtime_args=rt,
                        opt_level=O3,
                        config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
                    )
                )

            for w in range(W):
                core = next(w_iter)
                vc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*core))
                opp = all_cores[link * per_link_cores + (1 - d) * (1 + W) + 1 + w]
                oc = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*opp))
                wid, nw = link * W + w, num_links * W
                start, end = wid * out_pages // nw, (wid + 1) * out_pages // nw
                in_row, row_off = start % Wt, start // Wt * Wt
                reader_rt.append((ttnn.CoreCoord(*core), [d, cps, start, end, in_row, row_off, 0, 1, recv_sem]))
                flow = _add_semaphore(desc, [core])
                teardown = _add_semaphore(desc, [core])
                client = [
                    mux_noc.x,
                    mux_noc.y,
                    w,
                    1,
                    channel_bytes,
                    mmap.channels + w * channel_bytes,
                    mmap.conn_info + w * MUX_CONN_INFO_BYTES,
                    mmap.handshake + w * L1_ALIGN,
                    flow,
                    teardown,
                    mmap.status,
                    mux_base_sem,
                ]
                writer_rt.append(
                    (
                        ttnn.CoreCoord(*core),
                        [vc.x, vc.y, oc.x, oc.y, 1, d, cps, in_row, row_off, start, end, 0, 1] + client,
                    )
                )
                compute_rt.append((ttnn.CoreCoord(*core), [start, end, d, 0, 1]))

    common = [
        rs_input.buffer_address(),
        rs_interm.buffer_address(),
        rs_output.buffer_address(),
        0,  # penult intermediate (tiled intermediate: none)
        ttnn.get_global_semaphore_address(sems[3]),  # barrier
        ttnn.get_global_semaphore_address(sems[0]),
        ttnn.get_global_semaphore_address(sems[1]),
        ttnn.get_global_semaphore_address(sems[2]),
        Ht,
        in_pages // 2,
    ]

    # ---- combine on every core the reduce-scatter leaves free, slice by slice in the ring's read order
    used = set(worker_cores) | set(mux_cores)
    plan_cores = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in used]
    part_len = S // RING
    part_tokens = [((my + d) % RING) * part_len for d in (2, 1, 3, 0)]
    part_sems = [recv_sem] + [_add_semaphore(desc, worker_cores) for _ in range(3)]
    combine_kernels, combine_cbs = _combine(
        plan_cores,
        combine,
        weights,
        indices,
        table,
        row_index,
        skip_row,
        rs_input,
        combine_shape,
        part_len,
        part_tokens,
        part_sems,
        receivers_noc,
    )
    n_combine = len(plan_cores)

    reader = ttnn.KernelDescriptor(
        kernel_source=RS_READER,
        core_ranges=worker_set,
        compile_time_args=reader_ct,
        named_compile_time_args=_named(reader_named),
        defines=[("FC_SLICE_WAIT", str(n_combine))] + [(f"FC_SEM_P{p}", str(part_sems[p])) for p in (1, 2, 3)],
        runtime_args=reader_rt,
        common_runtime_args=common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=RS_WRITER,
        core_ranges=worker_set,
        compile_time_args=writer_ct,
        named_compile_time_args=_named(writer_named),
        defines=[("USE_WORKER_MUX", "1")],
        runtime_args=writer_rt,
        common_runtime_args=common,
        config=ttnn.WriterConfigDescriptor(),
    )
    reduction = ttnn.KernelDescriptor(
        kernel_source=RS_REDUCTION,
        core_ranges=worker_set,
        named_compile_time_args=_named(compute_named),
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False),
    )
    desc.kernels = [reader, writer, reduction] + mux_kernels + combine_kernels
    desc.cbs = list(desc.cbs) + combine_cbs
    return desc


def _combine(
    cores,
    combine,
    weights,
    indices,
    table,
    row_index,
    skip_row,
    out,
    combine_shape,
    part_len,
    part_tokens,
    part_sems,
    receivers_noc,
):
    """op.py's row-indexed combine program on `cores` (fc_combine_*.cpp): every core deals its chunks of each part
    round-robin, and its writer signals part p's semaphore on every reduce-scatter reader core when it has written its
    share of the part."""
    crs = _crs(cores)
    n = len(cores)
    emb_dim = combine_shape[-1]
    num_experts = combine_shape[1]
    slice_cb_tiles = (emb_dim + TILE_ELEMS - 1) // TILE_ELEMS
    emb_dim_out_tiles = emb_dim // TILE_WIDTH
    slice_bytes = emb_dim * BF16_BYTES
    assert emb_dim % TILE_WIDTH == 0 and slice_cb_tiles <= 8 and emb_dim % TILE_ELEMS != 0, f"emb_dim {emb_dim}"
    tile = TILE_BYTES_BF16
    w_page = weights.buffer_aligned_page_size()

    cbs = []

    def cb(index, fmt, total, page):
        cbs.append(
            ttnn.CBDescriptor(
                total_size=total,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
            )
        )

    token_rows_bytes = num_experts * slice_cb_tiles * tile
    batch_experts = 2 * token_rows_bytes <= C0_BATCH_BUDGET_BYTES
    experts_per_batch = num_experts if batch_experts else 1
    combine_cb_size = 2 * token_rows_bytes if batch_experts else slice_cb_tiles * tile
    cb(CB_COMBINE, combine.dtype, combine_cb_size, tile)
    batch_weights = 2 * num_experts * tile <= C1_BATCH_BUDGET_BYTES
    weights_per_batch = num_experts if batch_weights else 1
    cb(CB_WEIGHTS, weights.dtype, 2 * num_experts * tile if batch_weights else tile, tile)
    table_pages, table_page, table_apage = (
        table.buffer_num_pages(),
        table.buffer_page_size(),
        table.buffer_aligned_page_size(),
    )
    cb(CB_DISPATCH_TABLE, table.dtype, table_pages * table_apage, table_apage)
    idx_page, idx_apage = indices.buffer_page_size(), indices.buffer_aligned_page_size()
    cb(CB_INDICES, indices.dtype, TOKENS_PER_CHUNK * idx_apage, idx_apage)
    cb(CB_WEIGHT_PAGES, weights.dtype, TOKENS_PER_CHUNK * w_page, TOKENS_PER_CHUNK * w_page)
    ri_apage = row_index.buffer_aligned_page_size()
    cb(CB_ROW_INDEX, ttnn.uint32, TOKENS_PER_CHUNK * ri_apage, TOKENS_PER_CHUNK * ri_apage)
    cb(CB_OUTPUT, out.dtype, TOKENS_PER_CHUNK * slice_cb_tiles * tile, tile)
    cb(CB_ROWMAJOR, out.dtype, TOKENS_PER_CHUNK * slice_cb_tiles * tile, tile)

    reader_ct = [num_experts, slice_cb_tiles, slice_bytes, experts_per_batch] + _accessor(combine)
    reader_ct += [1, skip_row, ri_apage, list(combine.padded_shape)[0], combine_cb_size // tile] + _accessor(row_index)
    compute_ct = [num_experts, slice_cb_tiles, table_pages, 1]
    writer_ct = [
        num_experts,
        slice_cb_tiles,
        emb_dim_out_tiles,
        table_pages,
        table_page,
        table_apage,
        idx_page,
        idx_apage,
    ]
    writer_ct += _accessor(weights) + _accessor(out) + _accessor(table) + _accessor(indices)
    writer_ct += [1, 1, w_page, weights_per_batch, emb_dim_out_tiles]

    part_chunks = part_len // TOKENS_PER_CHUNK
    receivers = [v for r in receivers_noc for v in (r.x, r.y)]
    reader_rt, compute_rt, writer_rt = [], [], []
    token_start = 0
    for i, (x, y) in enumerate(cores):
        # part p's chunk j is global chunk p * part_chunks + j, dealt to core (p * part_chunks + j) % n
        part_args = [len(part_tokens), n * TOKENS_PER_CHUNK]
        chunks = 0
        for p, t0 in enumerate(part_tokens):
            j0 = (i + n - (p * part_chunks) % n) % n
            cnt = (part_chunks - j0 + n - 1) // n if j0 < part_chunks else 0
            part_args += [t0 + j0 * TOKENS_PER_CHUNK, cnt]
            chunks += cnt
        core = ttnn.CoreCoord(x, y)
        reader_rt.append(
            (core, [combine.buffer_address(), token_start, chunks, 0, row_index.buffer_address()] + part_args)
        )
        compute_rt.append((core, [token_start, chunks]))
        writer_rt.append(
            (
                core,
                [
                    weights.buffer_address(),
                    out.buffer_address(),
                    table.buffer_address(),
                    indices.buffer_address(),
                    token_start,
                    chunks,
                    0,
                ]
                + part_args
                + list(part_sems)
                + [len(receivers_noc)]
                + receivers,
            )
        )
        token_start += chunks * TOKENS_PER_CHUNK

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=FC_READER,
            core_ranges=crs,
            compile_time_args=reader_ct,
            runtime_args=reader_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=COMPUTE_KERNEL,
            core_ranges=crs,
            compile_time_args=compute_ct,
            runtime_args=compute_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, dst_full_sync_en=False
            ),
        ),
        ttnn.KernelDescriptor(
            kernel_source=FC_WRITER,
            core_ranges=crs,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    return kernels, cbs

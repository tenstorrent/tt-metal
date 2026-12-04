# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_pad program descriptors (one per built regime).

extension_band     : one band-writer kernel role (in place: write-only, or read-modify-write) per DM RISC lane.
new_storage_tiles  : reader (RISCV_1) + writer (RISCV_0); no compute kernel (pure data move).
new_storage_rows   : rows reader (RISCV_1) + rows writer (RISCV_0).
typecast           : the new_storage_tiles reader + writer on an identity walk with a copy compute kernel between
                     them (bfloat8_b <-> bfloat16 casts of the bf8b round trip, Refinement 11).

Every structural value comes from the host plan (g6_pad.py `make_plan`), the single source of truth for the
block knobs. Per-core RT args hold only range start / count / buffer address / fill bits; the descriptor
builders also return the RT-arg slots that change per call so a cached descriptor can be patched.
"""

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).parent / "kernels"

CB_FILL_TILE = 0  # one page of c (constant NoC-write source, scratch of its writer kernel)
CB_FILL_TILE_LANE1 = 2  # second lane's own fill page (band split across both DM RISCs)
CB_INPUT_TILES = 1  # assembly slots of one output block (new_storage_*)
CB_BAND_SLOTS = 3  # extension rmw: lane 0's tile slots
CB_BAND_SLOTS_LANE1 = 4  # extension rmw: lane 1's tile slots
CB_STAGING = 5  # new_storage_rows: the reader's realignment staging slot
CB_PATCH_TILE = 6  # new_storage_tiles: page of the edge-patch value when it differs from c (single-core fp32 quirk)
CB_CAST_OUT = 7  # typecast: tiles of the cast's output format (compute -> writer)

# RT-arg indices that vary per call (patched on a cache hit).
RT_ADDR = 0
RT_FILL_BITS = 3
RT_PATCH_BITS = 5  # new_storage_tiles writer only


def _cb(index, total_size, page_size, dtype, cores):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)],
    )


def _dm_config(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=ttnn.NOC.NOC_1 if noc else ttnn.NOC.NOC_0)


def _core_set(plan, device, ncores):
    """The first ncores worker cores in row-wise order: of the device grid, or of sub_core_grids."""
    scg = plan.get("sub_core_grids")
    if scg is not None:
        first = ttnn.corerange_to_cores(scg, None, True)[0]
        return ttnn.num_cores_to_corerangeset_in_subcoregrids(first, ncores, scg, True)
    return ttnn.num_cores_to_corerangeset(ncores, device.compute_with_storage_grid_size(), True)


def _core_assignment(plan, device):
    """Contiguous unit ranges in row-wise core order (split_work_to_cores, row_wise=True)."""
    core_set = _core_set(plan, device, plan["ncores"])
    (n, all_cores, g1, g2, units_g1, units_g2) = ttnn.split_work_to_cores(core_set, plan["n_units"], True)
    cores = ttnn.corerange_to_cores(all_cores, None, True)
    g1_cores = set((c.x, c.y) for c in ttnn.corerange_to_cores(g1, None, True))
    ranges = []
    start = 0
    for c in cores:
        cnt = units_g1 if (c.x, c.y) in g1_cores else units_g2
        ranges.append((c, start, cnt))
        start += cnt
    assert start == plan["n_units"], (start, plan["n_units"])
    return all_cores, ranges, units_g1


def _source_prefix(plan, t):
    """Source-bearing units in the flat output-unit range [0, t) -- the kernels' NdWalker predicate
    (g6_pad_common.hpp) counted in closed form over its mixed radix."""
    g = plan["geometry"]
    D, ext, iext, low = g["ndims"], g["out_ext"], g["in_ext"], g["low"]
    total_bearing = 1
    for k in range(D):
        total_bearing *= iext[k]
    if t >= plan["n_units"]:
        return total_bearing
    idx = [0] * D
    for k in reversed(range(D)):
        idx[k] = t % ext[k]
        t //= ext[k]
    inner = [1] * D
    for k in reversed(range(D - 1)):
        inner[k] = inner[k + 1] * iext[k + 1]
    n = 0
    for k in range(D):
        n += min(max(idx[k] - low[k], 0), iext[k]) * inner[k]
        if not (low[k] <= idx[k] < low[k] + iext[k]):
            break
    return n


def _cost_split(plan, lo, hi, weights):
    """Cut [lo, hi) into len(weights) contiguous pieces whose cost (copy_cost per source-bearing unit,
    fill_cost per fill-only unit) is proportional to the integer weights. Returns len + 1 boundaries."""
    nparts = sum(weights)
    wc, wf = plan["copy_cost"], plan["fill_cost"]
    src_lo = _source_prefix(plan, lo)

    def cost(t):
        s = _source_prefix(plan, t) - src_lo
        return wc * s + wf * (t - lo - s)

    total = cost(hi)
    bounds = [lo]
    acc = 0
    for wk in weights[:-1]:
        acc += wk
        target = total * acc  # cost(t) * nparts >= target, smallest t
        a, b = bounds[-1], hi
        while a < b:
            m = (a + b) // 2
            if cost(m) * nparts >= target:
                b = m
            else:
                a = m + 1
        bounds.append(a)
    bounds.append(hi)
    return bounds


def _new_storage_assignment(plan, device):
    """Per-core (core, start_a, count_a, start_b, count_b) for new_storage (split_mode knob):
    0 = equal-count contiguous ranges (split_work_to_cores; count_b = 0);
    1 = cost-weighted contiguous ranges (copy units cost copy_cost, fill-only units fill_cost);
    2 = two segments per core: a cost-weighted slice of the region holding every source-bearing unit
        (outer dim index < its low + input extent) and an equal slice of the fill-only rest.
    The core set is the same rectangular row-wise range in every mode (BB-17)."""
    mode = plan["split_mode"]
    if mode == 0:
        all_cores, ranges, units_max = _core_assignment(plan, device)
        return all_cores, [(c, s, n, 0, 0) for c, s, n in ranges], units_max
    ncores = plan["ncores"]
    all_cores = _core_set(plan, device, ncores)
    cores = ttnn.corerange_to_cores(all_cores, None, True)
    n_units = plan["n_units"]
    boundary = n_units
    if mode == 2:
        g = plan["geometry"]
        inner = 1
        for k in range(1, g["ndims"]):
            inner *= g["out_ext"][k]
        boundary = min(n_units, (g["low"][0] + g["in_ext"][0]) * inner)
    weights = [1] * ncores
    seg_a = _cost_split(plan, 0, boundary, weights)
    seg_b = _cost_split(plan, boundary, n_units, weights) if boundary < n_units else [n_units] * (ncores + 1)
    ranges = [(c, seg_a[i], seg_a[i + 1] - seg_a[i], seg_b[i], seg_b[i + 1] - seg_b[i]) for i, c in enumerate(cores)]
    assert sum(r[2] + r[4] for r in ranges) == n_units
    return all_cores, ranges, max(r[2] + r[4] for r in ranges)


def _geometry_ct(plan):
    g = plan["geometry"]
    return [g["ndims"]] + g["out_ext"] + g["in_ext"] + g["low"] + g["in_stride"]


def build_extension_descriptor(plan, tensor):
    """extension_band: write c into the newly logical band of the input's own tiles, in place."""
    device = tensor.device()
    all_cores, ranges, units_g1 = _core_assignment(plan, device)
    tile_bytes = plan["tile_bytes"]
    lanes = plan["band_lanes"]
    rmw = plan["rmw"]
    per_lane = max(1, -(-units_g1 // lanes))
    # The per-core range is split between the lanes; the block knob is per lane.
    band_block_tiles = min(plan["band_block_tiles"] or per_lane, per_lane)

    segs = list(plan["band_segments"]) + [(0, 0)] * (4 - len(plan["band_segments"]))
    accessor_ct = ttnn.TensorAccessorArgs(tensor).get_compile_time_args()

    cbs = []
    kernels = []
    patches = []  # (kernel index, x, y)
    lane_cfgs = [
        (CB_FILL_TILE, CB_BAND_SLOTS, ttnn.WriterConfigDescriptor()),  # RISCV_0 / NOC1
        (CB_FILL_TILE_LANE1, CB_BAND_SLOTS_LANE1, ttnn.ReaderConfigDescriptor()),  # RISCV_1 / NOC0
    ][:lanes]
    for lane, (cb_index, cb_slots, config) in enumerate(lane_cfgs):
        cbs.append(_cb(cb_index, tile_bytes, tile_bytes, tensor.dtype, all_cores))
        if rmw:
            cbs.append(_cb(cb_slots, band_block_tiles * tile_bytes, tile_bytes, tensor.dtype, all_cores))
        ct = [cb_index, plan["elem_bytes"], tile_bytes, plan["in_tiles_h"], plan["in_tiles_w"], band_block_tiles]
        ct.append(len(plan["band_segments"]))
        for off, ln in segs:
            ct += [off, ln]
        ct += [int(rmw), int(plan["bfp8"]), plan["edge_row"], plan["edge_col"], cb_slots, plan["fill_seed_bytes"]]
        ct += accessor_ct
        rt = ttnn.RuntimeArgs()
        for c, start, cnt in ranges:
            first = -(-cnt // lanes) if lanes > 1 else cnt
            lane_start, lane_cnt = (start, first) if lane == 0 else (start + first, cnt - first)
            rt[c.x][c.y] = [tensor.buffer_address(), lane_start, lane_cnt, plan["fill_bits"]]
            patches.append((len(kernels), c.x, c.y))
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL_DIR / "g6_pad_band_writer.cpp"),
                core_ranges=all_cores,
                compile_time_args=ct,
                runtime_args=rt,
                config=config,
            )
        )
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    plan["band_block_tiles_used"] = band_block_tiles
    return desc, patches


def _blocking(plan, units_g1):
    """Block extent and input depth: block_tiles only when a core holds enough units to overlap read and store
    (path gate), clamped by the L1 cap."""
    pipelined = plan["block_tiles"] and units_g1 >= plan["pipeline_min_units"]
    block = min(plan["block_tiles"] if pipelined else units_g1, units_g1, plan["block_tiles_cap"])
    block = max(1, block)
    num_blocks_max = -(-units_g1 // block)
    depth = max(1, min(plan["input_depth_blocks"], num_blocks_max))
    plan["block_tiles_used"] = block
    plan["input_depth_blocks_used"] = depth
    return block, depth


def _rt_args(plan, device, output_tensor, ranges, input_tensor, two_segments):
    # bank_stagger: rotate core i's walk so it begins on bank (i mod n_banks) instead of (start mod n_banks)
    # -- contiguous equal ranges otherwise start many cores on the same few banks. 0 = in-order walk.
    n_banks = ttnn.get_memory_view(device, output_tensor.memory_config().buffer_type).num_banks
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    patches_in, patches_out = [], []

    def rot_of(i, start, cnt):
        return ((i - start) % n_banks) % cnt if (plan["bank_stagger"] and cnt) else 0

    for i, (c, start, cnt, start_b, cnt_b) in enumerate(ranges):
        rot, rot_b = rot_of(i, start, cnt), rot_of(i, start_b, cnt_b)
        seg_b = [start_b, cnt_b, rot_b] if two_segments else []  # RT args read only under two_segments
        reader_rt[c.x][c.y] = [input_tensor.buffer_address(), start, cnt, rot] + seg_b
        writer = [output_tensor.buffer_address(), start, cnt, plan["fill_bits"], rot]
        if plan["regime"] == "new_storage_tiles":
            writer.append(plan["patch_bits"])
        writer_rt[c.x][c.y] = writer + seg_b
        patches_in.append((0, c.x, c.y))
        patches_out.append((1, c.x, c.y))
    return reader_rt, writer_rt, patches_in, patches_out


def _program(plan, all_cores, cbs, reader_src, reader_ct, reader_rt, writer_src, writer_ct, writer_rt):
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / reader_src),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_1, plan["reader_noc"]),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / writer_src),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        config=_dm_config(ttnn.DataMovementProcessor.RISCV_0, plan["writer_noc"]),
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)


def build_new_storage_descriptor(plan, input_tensor, output_tensor):
    """new_storage_tiles: assemble every output tile once in L1 and write it once."""
    device = input_tensor.device()
    all_cores, ranges, units_g1 = _new_storage_assignment(plan, device)  # units_g1: largest per-core count
    tile_bytes = plan["tile_bytes"]
    block_tiles, depth = _blocking(plan, units_g1)
    cbs = [
        _cb(CB_FILL_TILE, tile_bytes, tile_bytes, input_tensor.dtype, all_cores),
        _cb(CB_INPUT_TILES, depth * block_tiles * tile_bytes, tile_bytes, input_tensor.dtype, all_cores),
    ]
    split_patch = plan["split_patch_page"] and (plan["edge_row"] or plan["edge_col"])
    if split_patch:
        cbs.append(_cb(CB_PATCH_TILE, tile_bytes, tile_bytes, input_tensor.dtype, all_cores))
    two_segments = int(plan["split_mode"] == 2)
    geom = _geometry_ct(plan)
    reader_ct = [CB_INPUT_TILES, tile_bytes, block_tiles, input_tensor.buffer_aligned_page_size(), two_segments]
    reader_ct += geom + ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    writer_ct = [CB_FILL_TILE, CB_INPUT_TILES, plan["elem_bytes"], tile_bytes, block_tiles]
    writer_ct += [plan["edge_row"], plan["edge_col"], output_tensor.buffer_aligned_page_size()]
    writer_ct += [plan["fill_seed_bytes"], int(plan["fill_upfront"]), two_segments, int(plan["bfp8"])]
    writer_ct += [CB_PATCH_TILE if split_patch else CB_FILL_TILE]
    writer_ct += geom + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    reader_rt, writer_rt, p_in, p_out = _rt_args(plan, device, output_tensor, ranges, input_tensor, two_segments)
    desc = _program(
        plan, all_cores, cbs, "g6_pad_reader.cpp", reader_ct, reader_rt, "g6_pad_writer.cpp", writer_ct, writer_rt
    )
    return desc, (p_in, p_out)


def build_rows_descriptor(plan, input_tensor, output_tensor):
    """new_storage_rows: assemble every output page chunk once in L1 and write it once."""
    device = input_tensor.device()
    all_cores, ranges, units_g1 = _new_storage_assignment(plan, device)
    slot = plan["slot_bytes"]
    block, depth = _blocking(plan, units_g1)
    cbs = [
        _cb(CB_FILL_TILE, slot, slot, input_tensor.dtype, all_cores),
        _cb(CB_INPUT_TILES, depth * block * slot, slot, input_tensor.dtype, all_cores),
        _cb(CB_STAGING, slot + 64, slot + 64, input_tensor.dtype, all_cores),
    ]
    two_segments = int(plan["split_mode"] == 2)
    geom = _geometry_ct(plan)
    common = [plan["cpp"], plan["row_chunk_bytes"], plan["out_page_bytes"], plan["out_row_bytes"]]
    common += [plan["in_row_bytes"], plan["lw"]]
    reader_ct = [CB_INPUT_TILES, CB_STAGING, slot, block] + common
    reader_ct += [plan["in_page_bytes"], plan["in_pages_per_row"], input_tensor.buffer_aligned_page_size()]
    reader_ct += [plan["src_align"], two_segments]
    reader_ct += geom + ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    writer_ct = [CB_FILL_TILE, CB_INPUT_TILES, plan["elem_bytes"], slot, block] + common
    writer_ct += [plan["out_pages_per_row"], output_tensor.buffer_aligned_page_size()]
    writer_ct += [plan["fill_seed_bytes"], int(plan["fill_upfront"]), two_segments]
    writer_ct += geom + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    reader_rt, writer_rt, p_in, p_out = _rt_args(plan, device, output_tensor, ranges, input_tensor, two_segments)
    desc = _program(
        plan,
        all_cores,
        cbs,
        "g6_pad_rows_reader.cpp",
        reader_ct,
        reader_rt,
        "g6_pad_rows_writer.cpp",
        writer_ct,
        writer_rt,
    )
    return desc, (p_in, p_out)


def build_typecast_descriptor(plan, input_tensor, output_tensor):
    """typecast: every tile of the input read once (g6_pad_reader, identity walk), cast by a copy compute kernel
    (unpack in the input's format, pack in the output's) and written once (g6_pad_writer, no fill / patch)."""
    device = input_tensor.device()
    all_cores, ranges, units_g1 = _new_storage_assignment(plan, device)
    in_tile, out_tile = plan["tile_bytes"], plan["out_tile_bytes"]
    block_tiles, depth = _blocking(plan, units_g1)
    cbs = [
        _cb(CB_FILL_TILE, out_tile, out_tile, output_tensor.dtype, all_cores),
        _cb(CB_INPUT_TILES, depth * block_tiles * in_tile, in_tile, input_tensor.dtype, all_cores),
        _cb(CB_CAST_OUT, depth * block_tiles * out_tile, out_tile, output_tensor.dtype, all_cores),
    ]
    geom = _geometry_ct(plan)
    reader_ct = [CB_INPUT_TILES, in_tile, block_tiles, input_tensor.buffer_aligned_page_size(), 0]
    reader_ct += geom + ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args()
    writer_ct = [CB_FILL_TILE, CB_CAST_OUT, plan["elem_bytes"], out_tile, block_tiles, 0, 0]
    writer_ct += [output_tensor.buffer_aligned_page_size(), plan["fill_seed_bytes"], 0, 0, int(plan["bfp8"])]
    writer_ct += [CB_FILL_TILE]
    writer_ct += geom + ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args()
    reader_rt, writer_rt, p_in, p_out = _rt_args(plan, device, output_tensor, ranges, input_tensor, 0)
    desc = _program(
        plan, all_cores, cbs, "g6_pad_reader.cpp", reader_ct, reader_rt, "g6_pad_writer.cpp", writer_ct, writer_rt
    )
    compute_rt = ttnn.RuntimeArgs()
    for c, _, cnt, _, _ in ranges:
        compute_rt[c.x][c.y] = [-(-cnt // block_tiles) * block_tiles]  # nominal: the reader pushes whole blocks
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "g6_pad_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[CB_INPUT_TILES, CB_CAST_OUT],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(),
    )
    # Reader / writer stay kernels 0 / 1 (the RT-arg patch indices); compute is kernel 2.
    desc = ttnn.ProgramDescriptor(kernels=[desc.kernels[0], desc.kernels[1], compute], semaphores=[], cbs=cbs)
    return desc, (p_in, p_out)

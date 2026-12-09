# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tile_bank_affine (perf round 2): R1 tile_stream with a bank-affine tile split.

DRAM interleaved page p lives in bank p % nb, and pages p, p+nb, p+2nb... sit adjacent in that bank (stride =
aligned page). Baseline gives each core a contiguous tile range (touches every bank). Candidate: bank b's pages
are split over a group of cores; each core owns pages first, first+nb, ..., (count of them) -> one bank only.

Variants (env TBA_VARIANT):
  base        real op, untouched (monkeypatch not installed)
  stride1     this copy, contiguous ranges (stride 1): checks the copied kernels are neutral
  rm          bank-affine, core k (row-major) -> bank k % nb (a bank's cores spread over the grid)
  rmblk       bank-affine, row-major cores grouped: first c_0 cores -> bank 0, next c_1 -> bank 1 ...
  near        bank-affine, each bank gets the free cores nearest its NoC0-optimal worker (round-robin pick)
  rm_burst / near_burst   + one NoC transfer per block (block tiles adjacent in the bank; only without face skip)
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn
from ttnn.operations.gen_typecast import gen_typecast_program_descriptor as _pd

HERE = Path(__file__).parent / "kernels"
VARIANT = os.environ.get("TBA_VARIANT", "base")


def _assign_cores(device, grid, nb, counts_per_bank, mode):
    """Return per bank a list of CoreCoord (len = counts_per_bank[b])."""
    total = sum(counts_per_bank)
    if mode in ("rm", "rmblk"):
        cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(total)]
        out = [[] for _ in range(nb)]
        if mode == "rm":
            k = 0
            # round-robin over banks while each still needs cores
            need = list(counts_per_bank)
            while k < total:
                for b in range(nb):
                    if need[b] and k < total:
                        out[b].append(cores[k])
                        need[b] -= 1
                        k += 1
        else:
            k = 0
            for b in range(nb):
                out[b] = cores[k : k + counts_per_bank[b]]
                k += counts_per_bank[b]
        return out
    # near
    table = device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)
    free = {(x, y) for x in range(grid.x) for y in range(grid.y)}
    out = [[] for _ in range(nb)]
    need = list(counts_per_bank)
    while any(need):
        for b in range(nb):
            if not need[b]:
                continue
            bx, by = table[b].x, table[b].y
            x, y = min(free, key=lambda c: (abs(c[0] - bx) + abs(c[1] - by), abs(c[1] - by), c))
            free.remove((x, y))
            out[b].append(ttnn.CoreCoord(x, y))
            need[b] -= 1
    return out


def _applies(input_tensor, output_tensor):
    if input_tensor.layout != ttnn.TILE_LAYOUT:
        return False
    if (input_tensor.dtype, output_tensor.dtype) in _pd.BIT_IDENTICAL_ARMS:
        return False
    for t in (input_tensor, output_tensor):
        mc = t.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            return False
    grid = input_tensor.device().compute_with_storage_grid_size()
    return _pd._tensor_tiles(tuple(input_tensor.shape)) >= grid.x * grid.y


def create_program_descriptor(input_tensor, output_tensor):
    if VARIANT == "base" or not _applies(input_tensor, output_tensor):
        return _pd.create_program_descriptor(input_tensor, output_tensor)
    return _bank_affine(input_tensor, output_tensor, VARIANT)


def _bank_affine(input_tensor, output_tensor, variant):
    device = input_tensor.device()
    logical_shape = tuple(input_tensor.shape)
    out_dtype = output_tensor.dtype
    in_page_bytes = input_tensor.buffer_page_size()
    out_page_bytes = output_tensor.buffer_page_size()
    N = _pd._tensor_tiles(logical_shape)
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    nb = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks

    # (core, first_page, count) per core; stride
    work = []
    if variant == "stride1":
        stride = 1
        (_, _, g1, g2, t1, t2) = ttnn.split_work_to_cores(grid, N, row_wise=True)
        cores = list(ttnn.corerange_to_cores(g1, row_wise=True)) if t1 else []
        cores2 = list(ttnn.corerange_to_cores(g2, row_wise=True)) if t2 else []
        s = 0
        for c in cores:
            work.append((c, s, t1, t1, 0))
            s += t1
        for c in cores2:
            work.append((c, s, t2, t2, 0))
            s += t2
        assert s == N
    elif variant.startswith("bm"):
        # bank-major split: sequence = bank 0's pages, bank 1's pages, ...; contiguous equal chunks (same per-core
        # max as split_work_to_cores); a chunk straddling a bank boundary is two segments. Chunk j goes to cores
        # ordered so that consecutive chunks (same bank) are spread: core k has key (k % nb, k // nb).
        stride = nb
        tiles_b = [(N - b + nb - 1) // nb for b in range(nb)]
        (_, _, g1, g2, t1, t2) = ttnn.split_work_to_cores(grid, N, row_wise=True)
        n1 = g1.num_cores() if t1 else 0
        n2 = g2.num_cores() if t2 else 0
        counts = [t1] * n1 + [t2] * n2
        rm_cores = [ttnn.CoreCoord(k % grid.x, k // grid.x) for k in range(len(counts))]
        order = sorted(range(len(counts)), key=lambda k: (k % nb, k // nb))
        seq = [b + i * nb for b in range(nb) for i in range(tiles_b[b])]
        s = 0
        for j, cnt in enumerate(counts):
            chunk = seq[s : s + cnt]
            c0 = 1
            while c0 < cnt and chunk[c0] == chunk[c0 - 1] + nb:
                c0 += 1
            assert all(chunk[i] == chunk[i - 1] + nb for i in range(c0 + 1, cnt)), "chunk spans > 2 banks"
            work.append((rm_cores[order[j]], chunk[0], cnt, c0, chunk[c0] if c0 < cnt else 0))
            s += cnt
        assert s == N
    else:
        stride = nb
        mode = variant.replace("_burst", "")
        tiles_b = [(N - b + nb - 1) // nb for b in range(nb)]
        cores_b = [ncores // nb + (1 if b < ncores % nb else 0) for b in range(nb)]
        cores_b = [min(c, t) for c, t in zip(cores_b, tiles_b)]
        per_bank = _assign_cores(device, grid, nb, cores_b, mode)
        for b in range(nb):
            c_b = cores_b[b]
            base, rem = divmod(tiles_b[b], c_b)
            k = 0
            for j, core in enumerate(per_bank[b]):
                cnt = base + (1 if j < rem else 0)
                work.append((core, b + k * nb, cnt, cnt, 0))
                k += cnt
            assert k == tiles_b[b]
    core_tiles_max = max(w[2] for w in work)
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(w[0], w[0]) for w in work])

    block_tiles, effective_depth = _pd.plan_blocks(core_tiles_max, in_page_bytes, out_page_bytes, 0)
    cb_pages = effective_depth * block_tiles

    w = logical_shape[-1]
    h = logical_shape[-2] if len(logical_shape) >= 2 else 1
    w_tail, h_tail = w % 32, h % 32
    Wt, Ht = _pd._div_up(w, 32), _pd._div_up(h, 32)
    mask_pad_columns = int(out_dtype == ttnn.bfloat8_b and w % 16 != 0)
    in_hdr, in_face = _pd._tile_geometry(input_tensor.dtype, in_page_bytes)
    out_hdr, out_face = _pd._tile_geometry(out_dtype, out_page_bytes)
    face_skip = (1 <= w_tail <= 16) or (1 <= h_tail <= 16)
    # burst: a block whose tiles are all whole (no dead faces) moves in ONE NoC transfer; others per tile
    burst = int(variant.endswith("_burst") and stride == nb)

    cb_in = ttnn.CBDescriptor(
        total_size=cb_pages * in_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=_pd.CB_INPUT_TILES, data_format=input_tensor.dtype, page_size=in_page_bytes
            )
        ],
    )
    cb_out = ttnn.CBDescriptor(
        total_size=cb_pages * out_page_bytes,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=_pd.CB_OUTPUT_TILES, data_format=out_dtype, page_size=out_page_bytes)
        ],
    )
    reader_rt, writer_rt, compute_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for core, first, cnt, c0, f1 in work:
        reader_rt[core.x][core.y] = [first, cnt, c0, f1]
        writer_rt[core.x][core.y] = [first, cnt, c0, f1]
        compute_rt[core.x][core.y] = [cnt]

    reader_ct = [_pd.CB_INPUT_TILES, block_tiles, in_page_bytes, mask_pad_columns, Wt, w_tail]
    reader_ct += [0, _pd.CB_INPUT_STAGING, 0, 0, 0, _pd.STAGING_ALIGN, 1, Ht, h_tail, in_hdr, in_face, 0]
    reader_ct += [stride, burst]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    writer_ct = [
        _pd.CB_OUTPUT_TILES,
        block_tiles,
        out_page_bytes,
        0,
        _pd.CB_OUTPUT_STAGING,
        0,
        0,
        0,
        _pd.STAGING_ALIGN,
        1,
    ]
    writer_ct += [Wt, w_tail, Ht, h_tail, out_hdr, out_face, 0]
    writer_ct += [stride, burst]
    writer_ct.extend(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "gen_typecast_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[input_tensor.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "gen_typecast_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_pd.KERNEL_DIR / "gen_typecast_compute.cpp"),
        core_ranges=all_cores,
        compile_time_args=[_pd.CB_INPUT_TILES, _pd.CB_OUTPUT_TILES, block_tiles, 4],
        runtime_args=compute_rt,
        config=_pd._compute_config(input_tensor.dtype, out_dtype),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=[cb_in, cb_out])
    plan = {"regime": "tile_stream", "variant": variant, "num_cores": len(work), "block_tiles": block_tiles}
    print(
        f"TBA_PLAN variant={variant} N={N} nb={nb} cores={len(work)} max={core_tiles_max} block={block_tiles} "
        f"depth={effective_depth} burst={burst} face_skip={face_skip}",
        flush=True,
    )
    return pd, plan

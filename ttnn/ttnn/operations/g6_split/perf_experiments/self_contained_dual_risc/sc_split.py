# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf experiment B (g6_split) — self-contained per-RISC copy for the permute regime.

sc_split(x, split_size, dim, memory_config=None, variant="r2_m1_b16_p1_row")

Same contract, output specs and regime choice as g6_split (imported read-only from the op);
only the permute program differs: no cross-RISC CB handoff, each RISC instance reads its own
page range into its own scratch and writes it (kernels/sc_copy.cpp). Gather-regime calls are
forwarded to the real op unchanged.

variant = "r<R>_m<M>_b<B>_p<0|1>_<row|shard>"
    R  2 = both RISCs (NCRISC/NoC0 first half of a core's pages, BRISC/NoC1 the rest),
       n = NCRISC only, b = BRISC only
    M  fewest pages per CORE (num_cores = min(grid, ceil(P / M)))
    B  pages per block (scratch slot)
    p  1 = ping-pong pipelining (read of block k+1 issued before the writes of block k)
    row   = cores in row-wise grid order (as the op's baseline)
    shard = a sharded input's shard cores first (in shard order), then the rest of the grid
    own   = owner placement: a HEIGHT_SHARDED input whose shards are contiguous page runs puts
            each shard core on exactly its own shard (M ignored); otherwise as row
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn
import importlib

_op_mod = importlib.import_module("ttnn.operations.g6_split.g6_split")  # read-only reuse of validate / output specs
from ttnn.operations.g6_split.g6_split_program_descriptor import (
    CachedProgram,
    accessor_groups,
    page_grid,
    piece_table,
)

KERNEL = Path(__file__).parent / "kernels" / "sc_copy.cpp"
CB_SCRATCH = (0, 1)  # NCRISC, BRISC


def parse_variant(v):
    parts = v.split("_")
    out = {"riscs": "2", "min_pages": 1, "block": 16, "pipe": 1, "place": "row", "rw": False}
    for p in parts:
        if p == "rw":
            out["rw"] = True
        elif p in ("row", "shard"):
            out["place"] = p
        elif p[0] == "r":
            out["riscs"] = p[1:]
        elif p[0] == "m":
            out["min_pages"] = int(p[1:])
        elif p[0] == "b":
            out["block"] = int(p[1:])
        elif p[0] == "p":
            out["pipe"] = int(p[1:])
    return out


def _core_order(x, grid, place):
    every = ttnn.grid_to_cores(grid.x * grid.y, grid.x, grid.y, True)
    if place != "shard":
        return every
    mc = x.memory_config()
    if not mc.is_sharded() or mc.shard_spec is None:
        return every
    first = ttnn.corerange_to_cores(
        mc.shard_spec.grid, None, mc.shard_spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    )
    seen = {(c.x, c.y) for c in first}
    return list(first) + [c for c in every if (c.x, c.y) not in seen]


def owner_pages_per_shard(x):
    """Pages of one shard when every shard of x is a contiguous run of x's flat pages
    (HEIGHT_SHARDED, ROW_MAJOR orientation, shard width == padded width; TILE pages, or
    ROW_MAJOR rows); 0 otherwise (the caller falls back to the row-wise spread)."""
    mc = x.memory_config()
    if not mc.is_sharded() or mc.shard_spec is None:
        return 0
    if mc.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        return 0
    if mc.shard_spec.orientation != ttnn.ShardOrientation.ROW_MAJOR:
        return 0
    h, w = int(mc.shard_spec.shape[0]), int(mc.shard_spec.shape[1])
    W = int(x.padded_shape[-1])
    if w != W:
        return 0
    if x.layout == ttnn.TILE_LAYOUT:
        if h % 32:
            return 0
        return (h // 32) * math.ceil(W / 32)
    return h


def build_program_sc(x, pieces, page_lens, dg, variant):
    kn = parse_variant(variant)
    device = x.device()
    pg = page_grid(x)
    P = math.prod(pg)
    A_d = pg[dg]
    inner = math.prod(pg[dg + 1 :])
    grid = device.compute_with_storage_grid_size()
    in_apsz = x.buffer_aligned_page_size()
    page_bytes = x.buffer_page_size()

    pps = owner_pages_per_shard(x) if kn["place"] == "own" else 0
    if pps:
        # Owner placement: shard core c moves exactly its own shard's pages [c*pps, (c+1)*pps).
        order = _core_order(x, grid, "shard")
        num_cores = math.ceil(P / pps)
        cores = order[:num_cores]
        counts = [min(pps, P - c * pps) for c in range(num_cores)]
    else:
        order = _core_order(x, grid, "row" if kn["place"] == "own" else kn["place"])
        num_cores = max(1, min(len(order), math.ceil(P / kn["min_pages"])))
        cores = order[:num_cores]
        base, extra = divmod(P, num_cores)
        counts = [base + (1 if c < extra else 0) for c in range(num_cores)]
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

    if kn["rw"]:
        return _build_rw(x, pieces, page_lens, A_d, inner, P, cores, all_cores, counts, kn)
    riscs = {"2": (0, 1), "n": (0,), "b": (1,)}[kn["riscs"]]
    rt = {inst: ttnn.RuntimeArgs() for inst in riscs}
    g = 0
    max_inst_pages = 0
    for idx, c in enumerate(cores):
        n = counts[idx]
        if len(riscs) == 2:
            half = (n + 1) // 2
            rt[0][c.x][c.y] = [g, half]
            rt[1][c.x][c.y] = [g + half, n - half]
            max_inst_pages = max(max_inst_pages, half)
        else:
            rt[riscs[0]][c.x][c.y] = [g, n]
            max_inst_pages = max(max_inst_pages, n)
        g += n
    assert g == P

    block = max(1, min(kn["block"], max_inst_pages))
    pipe = kn["pipe"] if max_inst_pages > block else 0
    slots = 2 if pipe else 1
    scratch = slots * block * in_apsz

    gid, acc_ct, num_groups = accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    table_ct, table_tail = piece_table(list(page_lens), gid, apszs, extra_head=1)

    kernels, cbs = [], []
    for inst in riscs:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=scratch,
                core_ranges=all_cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH[inst], data_format=x.dtype, page_size=in_apsz)
                ],
            )
        )
        ct = [CB_SCRATCH[inst], block, pipe, A_d, inner, page_bytes, in_apsz, num_groups]
        ct += table_ct
        ct += list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ct += acc_ct
        cfg = ttnn.ReaderConfigDescriptor() if inst == 0 else ttnn.WriterConfigDescriptor()
        kd = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            core_ranges=all_cores,
            compile_time_args=ct,
            runtime_args=rt[inst],
            common_runtime_args=[0] * (1 + len(pieces) + len(table_tail)),
            config=cfg,
        )
        kernels.append((kd, "gather", table_tail))
    return CachedProgram(kernels, cbs, len(pieces))


OP_KERNELS = Path(_op_mod.__file__).parent / "kernels"


def _build_rw(x, pieces, page_lens, A_d, inner, P, cores, all_cores, counts, kn):
    """Attribution control: the op's OWN reader + writer kernels (cross-RISC CB handoff,
    read-only use of kernels/g6_split_reader.cpp / g6_split_writer.cpp) on this experiment's
    core placement. block / depth as the op's defaults (BLOCK_TILES 16, depth 2, no trids)."""
    in_apsz = x.buffer_aligned_page_size()
    page_bytes = x.buffer_page_size()
    max_n = max(counts)
    block = max(1, min(kn["block"], max_n))
    depth = 2
    rrt, wrt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    g = 0
    for idx, c in enumerate(cores):
        n = counts[idx]
        rrt[c.x][c.y] = [g, n]
        wrt[c.x][c.y] = [g, n]
        g += n
    cb = ttnn.CBDescriptor(
        total_size=depth * block * in_apsz,
        core_ranges=all_cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=x.dtype, page_size=in_apsz)],
    )
    rct = [0, block, 0, depth, 1, P] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    gid, acc_ct, num_groups = accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    table_ct, table_tail = piece_table(list(page_lens), gid, apszs)
    wct = [0, block, A_d, inner, page_bytes, 1, P, 0, depth, num_groups, in_apsz] + table_ct + acc_ct
    rk = ttnn.KernelDescriptor(
        kernel_source=str(OP_KERNELS / "g6_split_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=rct,
        runtime_args=rrt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    wk = ttnn.KernelDescriptor(
        kernel_source=str(OP_KERNELS / "g6_split_writer.cpp"),
        core_ranges=all_cores,
        compile_time_args=wct,
        runtime_args=wrt,
        common_runtime_args=[0] * (len(pieces) + len(table_tail)),
        config=ttnn.WriterConfigDescriptor(),
    )
    return CachedProgram([(rk, "reader", None), (wk, "writer", table_tail)], [cb], len(pieces))


_CACHE = {}


def sc_split(input_tensor, split_size, dim=0, *, memory_config=None, variant="r2_m1_b16_p1_row"):
    sizes, d = _op_mod.validate(input_tensor, split_size, dim, memory_config)
    device = input_tensor.device()
    shape = [int(v) for v in input_tensor.shape]
    piece_shapes = []
    for L in sizes:
        s = list(shape)
        s[d] = L
        piece_shapes.append(s)
    dtypes = _op_mod._output_dtypes(input_tensor, sizes, d)
    mcs = _op_mod._output_memory_configs(input_tensor, sizes, d, piece_shapes, memory_config)
    pieces = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(s), dt, input_tensor.layout, device, mc)
        for s, dt, mc in zip(piece_shapes, dtypes, mcs)
    ]
    if math.prod(shape) == 0:
        return pieces
    key = (
        _op_mod._spec_key(input_tensor),
        tuple(_op_mod._spec_key(p) for p in pieces),
        tuple(sizes),
        d,
        id(device),
        variant,
    )
    program = _CACHE.get(key)
    if program is None:
        regime, page_lens, dg = _op_mod._choose_regime(input_tensor, pieces, sizes, d)
        if regime != "permute":
            raise RuntimeError("sc_split: gather regime is out of this experiment's scope (use the real op)")
        program = build_program_sc(input_tensor, pieces, page_lens, dg, variant)
        _CACHE[key] = program
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces

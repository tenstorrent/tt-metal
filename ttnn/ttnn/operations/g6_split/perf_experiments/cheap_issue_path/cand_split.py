# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf idea C (cheap issue path) — candidate g6_split, experiment only.

cand_split(x, split_size, dim, memory_config=None) == g6_split, except that the permute regime is
built by build_program_permute_cand below (candidate kernels in ./kernels). The gather regime is
the op's own. Levers are picked by CAND_LEVERS (comma list, read when a program is built; part of
the program-cache key):

    hc     writer: host-precomputed cursor (o, i, j, k) in per-core RT args
    hoist  writer: one base-0 TensorAccessor, piece base as address offset
    op     writer: one-packet noc_async_write<page_bytes>
    rop    reader: one-packet noc_async_read<page_size>
    nfl    writer: no flush / pop after the last block
    nfb    reader: no cb_reserve_back before the first block
    fused  one kernel (BRISC) reads and writes, no reader kernel, no CB handoff
    fusedn as fused, on NCRISC
    grad   graduate/ kernels (graduation-ready reader + writer, host cursor RT args)
    lean   writer = kernels/cand_writer_lean.cpp (run cursor from the host, one accessor, one-packet
           writes, no last flush); combine with rop for the reader

The real op (ttnn/ttnn/operations/g6_split) is only imported, never modified.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import ttnn
import importlib

op_mod = importlib.import_module("ttnn.operations.g6_split.g6_split")
pd = importlib.import_module("ttnn.operations.g6_split.g6_split_program_descriptor")

KERNEL_DIR = Path(__file__).parent / "kernels"

ALL_LEVERS = ("grad", "lean", "nbar", "hc", "hoist", "op", "rop", "nfl", "nfb", "fused", "fusedn")


def levers():
    raw = os.environ.get("CAND_LEVERS", "")
    out = tuple(sorted(t.strip() for t in raw.split(",") if t.strip()))
    for t in out:
        assert t in ALL_LEVERS, f"unknown lever {t}"
    return out


class CandProgram(pd.CachedProgram):
    def descriptor(self, input_tensor, pieces):
        assert len(pieces) == self.K
        addrs = [p.buffer_address() for p in pieces]
        x_addr = input_tensor.buffer_address()
        for kd, role, tail in self.kernels:
            if role == "reader":
                kd.common_runtime_args = [x_addr]
            elif role == "writer":
                kd.common_runtime_args = addrs + tail
            elif role == "fused":
                kd.common_runtime_args = addrs + tail + [x_addr]
            else:
                kd.common_runtime_args = [x_addr] + addrs + tail
        return ttnn.ProgramDescriptor(kernels=[kd for kd, _, _ in self.kernels], semaphores=[], cbs=self.cbs)


def host_cursor(p, A_d, inner, page_lens):
    """(o, i, j, k) of input page p — the writer's on-device decode, done on the host."""
    slab = A_d * inner
    o = p // slab
    i = (p - o * slab) // inner
    k, start = 0, 0
    while k + 1 < len(page_lens) and i >= start + page_lens[k]:
        start += page_lens[k]
        k += 1
    return o, i, i - start, k


def build_program_permute_cand(input_tensor, pieces, page_lens, dg, lev) -> CandProgram:
    device = input_tensor.device()
    pg = pd.page_grid(input_tensor)
    P = math.prod(pg)
    A_d = pg[dg]
    inner = math.prod(pg[dg + 1 :])
    assert sum(page_lens) == A_d
    grid = device.compute_with_storage_grid_size()
    is_tile = input_tensor.layout == ttnn.TILE_LAYOUT
    bank_affine = pd.BANK_AFFINE and is_tile
    work = pd.plan_work(P, grid, ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks if bank_affine else 1)
    bank_stride = work["bank_stride"] if bank_affine else 1
    fused = "fused" in lev or "fusedn" in lev

    in_apsz = input_tensor.buffer_aligned_page_size()
    page_bytes = input_tensor.buffer_page_size()
    cb_depth_blocks = 1 if fused else work["cb_depth_blocks"]
    block_tiles = max(1, min(work["block_tiles"], pd.PERMUTE_CB_BUDGET_BYTES // (cb_depth_blocks * in_apsz)))
    all_cores = work["all_cores"]

    cb_page_stage = ttnn.CBDescriptor(
        total_size=cb_depth_blocks * block_tiles * in_apsz,
        core_ranges=all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=pd.CB_PAGE_STAGE, data_format=input_tensor.dtype, page_size=in_apsz)
        ],
    )

    num_cores = work["num_cores"]
    n_g1 = work["group_1"].num_cores()
    cores = ttnn.grid_to_cores(num_cores, grid.x, grid.y, True)
    reader_rt = ttnn.RuntimeArgs()
    writer_rt = ttnn.RuntimeArgs()
    order = sorted(range(num_cores), key=lambda c: (c % bank_stride, c // bank_stride))
    t_begin = 0
    for jj, idx in enumerate(order):
        core = cores[idx]
        n = work["pages_g1"] if jj < n_g1 else work["pages_g2"]
        p_begin = pd.walk_start_page(t_begin, P, bank_stride)
        reader_rt[core.x][core.y] = [p_begin, n]
        w = [p_begin, n]
        if "lean" in lev:
            o, i, j, k = host_cursor(p_begin, A_d, inner, list(page_lens))
            r = p_begin - (o * A_d + i) * inner
            w = [n, (o * page_lens[k] + j) * inner + r, (page_lens[k] - j) * inner - r, k, o]
        elif "hc" in lev or "grad" in lev:
            w += list(host_cursor(p_begin, A_d, inner, list(page_lens)))
        writer_rt[core.x][core.y] = w
        t_begin += n
    assert t_begin == P

    reader_ct = [pd.CB_PAGE_STAGE, block_tiles, work["read_trids"], cb_depth_blocks, bank_stride, P]
    reader_ct.extend(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())

    gid, acc_ct, num_groups = pd.accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    for p in pieces:
        assert p.buffer_page_size() == page_bytes
    table_ct, table_tail = pd.piece_table(list(page_lens), gid, apszs)
    writer_ct = [
        pd.CB_PAGE_STAGE,
        block_tiles,
        A_d,
        inner,
        page_bytes,
        bank_stride,
        P,
        0 if fused else work["write_trids"],
        cb_depth_blocks,
        num_groups,
        in_apsz,
    ]
    writer_ct += table_ct
    writer_ct += acc_ct

    wdef = {"nbar": "CAND_NBAR", "hc": "CAND_HC", "hoist": "CAND_HOIST", "op": "CAND_OP", "nfl": "CAND_NFL"}
    rdef = {"rop": "CAND_ROP", "nfb": "CAND_NFB"}
    writer_defines = [(wdef[t], "1") for t in lev if t in wdef]
    reader_defines = [(rdef[t], "1") for t in lev if t in rdef]

    if fused:
        writer_ct += list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
        writer_defines.append(("CAND_FUSED", "1"))
        if "rop" in lev and ("CAND_OP", "1") not in writer_defines:
            writer_defines.append(("CAND_OP", "1"))
        kd = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "cand_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            defines=writer_defines,
            runtime_args=writer_rt,
            common_runtime_args=[0] * (len(pieces) + len(table_tail) + 1),
            config=ttnn.ReaderConfigDescriptor() if "fusedn" in lev else ttnn.WriterConfigDescriptor(),
        )
        return CandProgram([(kd, "fused", table_tail)], [cb_page_stage], len(pieces))

    grad_dir = Path(__file__).parent / "graduate"
    reader_kernel = ttnn.KernelDescriptor(
        kernel_source=str(grad_dir / "g6_split_reader.cpp") if "grad" in lev else str(KERNEL_DIR / "cand_reader.cpp"),
        core_ranges=all_cores,
        compile_time_args=reader_ct,
        defines=reader_defines,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer_kernel = ttnn.KernelDescriptor(
        kernel_source=str(grad_dir / "g6_split_writer.cpp")
        if "grad" in lev
        else str(KERNEL_DIR / ("cand_writer_lean.cpp" if "lean" in lev else "cand_writer.cpp")),
        core_ranges=all_cores,
        compile_time_args=writer_ct,
        defines=writer_defines,
        runtime_args=writer_rt,
        common_runtime_args=[0] * (len(pieces) + len(table_tail)),
        config=ttnn.WriterConfigDescriptor(),
    )
    return CandProgram(
        [(reader_kernel, "reader", None), (writer_kernel, "writer", table_tail)], [cb_page_stage], len(pieces)
    )


_CACHE = {}


def cand_split(input_tensor, split_size, dim=0, *, memory_config=None) -> list:
    """g6_split with the candidate permute program (mirrors op_mod.g6_split)."""
    sizes, d = op_mod.validate(input_tensor, split_size, dim, memory_config)
    device = input_tensor.device()
    shape = [int(v) for v in input_tensor.shape]
    piece_shapes = []
    for L in sizes:
        s = list(shape)
        s[d] = L
        piece_shapes.append(s)
    dtypes = op_mod._output_dtypes(input_tensor, sizes, d)
    mcs = op_mod._output_memory_configs(input_tensor, sizes, d, piece_shapes, memory_config)
    pieces = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(s), dt, input_tensor.layout, device, mc)
        for s, dt, mc in zip(piece_shapes, dtypes, mcs)
    ]
    if math.prod(shape) == 0:
        return pieces
    lev = levers()
    # CAND_KNOBS="READ_TRIDS=2,WRITE_TRIDS=2,BANK_AFFINE=1": the op's parked host knobs, set for this build.
    knobs = os.environ.get("CAND_KNOBS", "")
    for item in filter(None, knobs.split(",")):
        name, val = item.split("=")
        setattr(pd, name, (val == "1") if name == "BANK_AFFINE" else int(val))
    lev = lev + (knobs,)
    key = (
        op_mod._spec_key(input_tensor),
        tuple(op_mod._spec_key(p) for p in pieces),
        tuple(sizes),
        d,
        id(device),
        lev,
    )
    program = _CACHE.get(key)
    if program is None:
        regime, page_lens, dg = op_mod._choose_regime(input_tensor, pieces, sizes, d)
        if regime == "permute":
            program = build_program_permute_cand(input_tensor, pieces, page_lens, dg, lev[:-1])
        else:
            program = pd.build_program_gather(input_tensor, pieces, sizes, d)
        _CACHE[key] = program
    ttnn.generic_op([input_tensor, *pieces], program.descriptor(input_tensor, pieces))
    return pieces

# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_split perf experiment A — source-owner copy for L1 inputs (permute regime).

g6_split_owner(x, split_size, dim, memory_config=None) has g6_split's exact call contract
(validation, output specs and allocation are reused from the op module, read-only). When x
lives in L1 and the split takes the permute regime (every output page is one whole input
page), each x page is NoC-written to its destination by the core whose L1 holds it; the op's
read -> CB -> write pipeline is not used. Otherwise it defers to the real op unchanged.

Variant (env OWNER_VARIANT or the `variant=` argument):
    nc1       one kernel per owner core on NCRISC (NoC0), destination via piece TensorAccessor
    br1       same on BRISC (NoC1)
    2risc     owner pages split between NCRISC and BRISC (cores with one page: NCRISC only)
    br2       2risc with BRISC (NoC1) first: one-page cores use BRISC, BRISC takes the larger half
    nc1_pre   nc1, destination (core, offset) precomputed on the host (L1 pieces only)
    2risc_pre 2risc + precomputed destinations

Page -> owner core comes from ttnn.reports.get_buffer_pages (logical core + page address of
every page of every live L1 buffer); it is taken once per program-cache key, and only
offsets relative to the buffer base are kept, so the cached program is patched per call
with the new base addresses exactly like the op's CachedProgram.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import importlib

import ttnn

op_mod = importlib.import_module("ttnn.operations.g6_split.g6_split")
pd = importlib.import_module("ttnn.operations.g6_split.g6_split_program_descriptor")

KERNEL = Path(__file__).parent / "kernels" / "owner_copy.cpp"
VARIANTS = ("nc1", "br1", "2risc", "br2", "nc1_pre", "2risc_pre")
MAX_RT_WORDS = 300  # per-core RT + common RT must stay below 341

_CACHE = {}
STATS = {}


def _page_map(device, tensor):
    """{page_index: (logical_core(x, y), offset from base)} for an L1 tensor."""
    addr = tensor.buffer_address()
    out = {}
    for pg in ttnn._ttnn.reports.get_buffer_pages(device):
        if pg.address == addr:
            out[int(pg.page_index)] = ((int(pg.core_x), int(pg.core_y)), int(pg.page_address) - addr)
    return out


def _runs(pages, apsz):
    """pages: sorted [(p, off)] of one RISC -> [(p0, pstride, n, off0)] (local stride = apsz)."""
    runs = []
    for p, off in pages:
        if runs:
            p0, s, n, o0 = runs[-1]
            if n == 1 and p > p0 and off == o0 + apsz:
                runs[-1] = (p0, p - p0, 2, o0)
                continue
            if n > 1 and p == p0 + n * s and off == o0 + n * apsz:
                runs[-1] = (p0, s, n + 1, o0)
                continue
        runs.append((p, 1, 1, off))
    return runs


def _dest(p, A_d, inner, lens):
    slab = A_d * inner
    o, rem = divmod(p, slab)
    i, r = divmod(rem, inner)
    start = 0
    for k, L in enumerate(lens):
        if i < start + L or k == len(lens) - 1:
            j = i - start
            return k, (o * L + j) * inner + r
        start += L


class OwnerProgram:
    def __init__(self, kernels, K):
        self.kernels = kernels  # [(KernelDescriptor, tail)]
        self.K = K

    def descriptor(self, x, pieces):
        addrs = [p.buffer_address() for p in pieces]
        for kd, tail in self.kernels:
            kd.common_runtime_args = [x.buffer_address()] + addrs + tail
        return ttnn.ProgramDescriptor(kernels=[kd for kd, _ in self.kernels], semaphores=[], cbs=[])


def build_owner_program(x, pieces, page_lens, dg, variant):
    device = x.device()
    pg = pd.page_grid(x)
    P = math.prod(pg)
    A_d = pg[dg]
    inner = math.prod(pg[dg + 1 :])
    apsz = x.buffer_aligned_page_size()
    page_bytes = x.buffer_page_size()

    src = _page_map(device, x)
    assert len(src) == P, f"page map has {len(src)} of {P} x pages"
    per_core = {}
    for p in range(P):
        core, off = src[p]
        per_core.setdefault(core, []).append((p, off))

    pre = variant.endswith("_pre") and all(p.memory_config().buffer_type == ttnn.BufferType.L1 for p in pieces)
    dmaps = [_page_map(device, p) for p in pieces] if pre else None
    vcache = {}

    def vxy(core):
        if core not in vcache:
            v = device.worker_core_from_logical_core(ttnn.CoreCoord(*core))
            vcache[core] = v.x | (v.y << 16)
        return vcache[core]

    two = variant.startswith("2risc") or variant == "br2"
    first_risc = "br" if variant in ("br1", "br2") else "nc"
    second_risc = "nc" if first_risc == "br" else "br"
    assign = {"nc": {}, "br": {}}
    for core, pages in per_core.items():
        if two and len(pages) >= 2:
            h = (len(pages) + 1) // 2
            assign[first_risc][core] = pages[:h]
            assign[second_risc][core] = pages[h:]
        else:
            assign[first_risc][core] = pages

    gid, acc_ct, num_groups = pd.accessor_groups(pieces)
    apszs = [p.buffer_aligned_page_size() for p in pieces]
    table_ct, table_tail = pd.piece_table(list(page_lens), gid, apszs, extra_head=1)
    used_pre = pre
    kernels = []
    for risc, cores in assign.items():
        if not cores:
            continue
        rt = ttnn.RuntimeArgs()
        args_by_core = {}
        for core, pages in cores.items():
            runs = _runs(pages, apsz)
            args = [len(runs)] + [w for run in runs for w in run]
            if pre:
                for p, _ in pages:
                    k, q = _dest(p, A_d, inner, page_lens)
                    dcore, doff = dmaps[k][q]
                    assert doff < (1 << 24) and k < 256
                    args += [vxy(dcore), doff | (k << 24)]
            args_by_core[core] = args
        if pre and max(len(a) for a in args_by_core.values()) + 1 + 3 * len(pieces) > MAX_RT_WORDS:
            used_pre = False
            args_by_core = {c: a[: 1 + 4 * a[0]] for c, a in args_by_core.items()}
        for core, args in args_by_core.items():
            rt[core[0]][core[1]] = args
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*c), ttnn.CoreCoord(*c)) for c in cores])
        ct = [A_d, inner, page_bytes, num_groups, apsz, 1 if used_pre else 0] + table_ct + acc_ct
        kd = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            core_ranges=crs,
            compile_time_args=ct,
            defines=[],
            runtime_args=rt,
            common_runtime_args=[0] * (1 + len(pieces) + len(table_tail)),
            config=ttnn.ReaderConfigDescriptor() if risc == "nc" else ttnn.WriterConfigDescriptor(),
        )
        kernels.append((kd, table_tail))
    STATS["last"] = {
        "variant": variant,
        "owner_cores": len(per_core),
        "max_pages_per_core": max(len(v) for v in per_core.values()),
        "pre": used_pre,
        "riscs": [r for r, c in assign.items() if c],
    }
    return OwnerProgram(kernels, len(pieces))


def g6_split_owner(input_tensor, split_size, dim=0, *, memory_config=None, variant=None):
    variant = variant or os.environ.get("OWNER_VARIANT", "nc1")
    assert variant in VARIANTS, variant
    x = input_tensor
    if x.memory_config().buffer_type != ttnn.BufferType.L1:
        STATS["last"] = {"fallback": "x not in L1"}
        return op_mod.g6_split(x, split_size, dim, memory_config=memory_config)
    sizes, d = op_mod.validate(x, split_size, dim, memory_config)
    device = x.device()
    shape = [int(v) for v in x.shape]
    piece_shapes = []
    for L in sizes:
        s = list(shape)
        s[d] = L
        piece_shapes.append(s)
    dtypes = op_mod._output_dtypes(x, sizes, d)
    mcs = op_mod._output_memory_configs(x, sizes, d, piece_shapes, memory_config)
    pieces = [
        ttnn.allocate_tensor_on_device(ttnn.Shape(s), dt, x.layout, device, mc)
        for s, dt, mc in zip(piece_shapes, dtypes, mcs)
    ]
    if math.prod(shape) == 0:
        return pieces
    key = (op_mod._spec_key(x), tuple(op_mod._spec_key(p) for p in pieces), tuple(sizes), d, id(device), variant)
    prog = _CACHE.get(key)
    if prog is None:
        regime, page_lens, dg = op_mod._choose_regime(x, pieces, sizes, d)
        if regime != "permute":
            for p in pieces:
                ttnn.deallocate(p)
            STATS["last"] = {"fallback": "gather regime"}
            return op_mod.g6_split(x, split_size, dim, memory_config=memory_config)
        prog = build_owner_program(x, pieces, page_lens, dg, variant)
        _CACHE[key] = prog
    ttnn.generic_op([x, *pieces], prog.descriptor(x, pieces))
    return pieces

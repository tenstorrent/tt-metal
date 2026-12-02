# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""sparse_sdpa_plan: the exact KV staging plan of a sparse_sdpa call, computed once and reused.

``plan = sparse_sdpa_plan(indices, kv_rows, grid)`` returns ``SparseSdpaPlan(indices, staged_rows)``:
  indices      [1,1,S,TOPK] uint32 DRAM: the input indices with every staged pick rewritten to its L1 slot
               (kv_plan::STAGED_BIT | holder core << 16 | slot) and every other pick unchanged;
  staged_rows  [1,1,128,128] uint32 DRAM: per owner ([0] count, then logical rows).
``ttnn.transformer.sparse_sdpa(q, kv, plan.indices, ..., staged_rows=plan.staged_rows)`` then copies the staged rows of
ITS kv into L1 and attends (no sampling or planning in the attention). The plan depends only on the indices, so every
call that shares them (GLM-5.3: a full layer and the shared layers reusing its top-k) reuses it with its own kv.
The attention grid must have >= 64 cores (slot holders are its first 64 cores); the plan can run on any grid, e.g. cores
the attention does not use. Kernel: ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_sdpa_plan.cpp
"""

from dataclasses import dataclass

import ttnn

KERNEL = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_sdpa_plan.cpp"
PAGES = 128  # kv_plan::PAGES: the row list is [1,1,PAGES,PAGE_WORDS]
PAGE_WORDS = 128
TOTAL_SLOTS = PAGES * PAGE_WORDS
BB = 128  # bin bytes: a count word and 30 entries (+1 overflow word)
MAX_KEYS = 1 << 16  # keys per owner (16-bit in the bin entries)


@dataclass
class SparseSdpaPlan:
    indices: ttnn.Tensor
    staged_rows: ttnn.Tensor

    def deallocate(self):
        ttnn.deallocate(self.indices)
        ttnn.deallocate(self.staged_rows)


def _cores(grid):
    out = []
    for r in grid.ranges():
        for y in range(r.start.y, r.end.y + 1):
            for x in range(r.start.x, r.end.x + 1):
                out.append(ttnn.CoreCoord(x, y))
    return out


def _align(n, a=64):
    return (n + a - 1) // a * a


def sparse_sdpa_plan(
    indices: ttnn.Tensor,
    kv_rows: int,
    grid: ttnn.CoreRangeSet,
    *,
    knee_pct: int = 60,
    owner_cap: int = 120,
    min_count: int = 2,
) -> SparseSdpaPlan:
    """Plan the exact KV staging of `indices` ([1,1,S,TOPK] uint32 row-major) for a cache of kv_rows rows. `grid` must be
    one rectangle (the plan's barriers multicast over it)."""
    device = indices.device()
    S, topk = indices.shape[2], indices.shape[3]
    cores = _cores(grid)
    assert len(grid.ranges()) == 1, "sparse_sdpa_plan needs a rectangular grid"
    G = len(cores)
    NP = 2 * G
    assert kv_rows <= NP * MAX_KEYS and kv_rows < (1 << 24), f"kv_rows {kv_rows} too large to plan on {G} cores"
    spo = PAGE_WORDS
    while NP * spo > TOTAL_SLOTS:
        spo //= 2
    assert spo >= 16, f"too many plan cores ({G})"
    owner_cap = min(owner_cap, spo)
    split = 1  # row segments per work unit: enough units for every RISC
    while split < 8 and S * split < 2 * NP and topk % (2 * split * 16) == 0:
        split *= 2
    max_units = -(-(S * split) // NP)
    rows = 0
    bins = _align(rows + max_units * (topk // split) * 4)
    inbox = bins + NP * BB
    lst = _align(inbox + NP * BB)
    cnt = _align(lst + 2 * spo * 4)
    vals = _align(cnt + -(-kv_rows // NP))
    risc_bytes = _align(vals + 8192 * 2 + NP * BB)  # distinct keys, then replies

    plan_idx = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, S, topk]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    staged_rows = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, PAGES, PAGE_WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    idx_dram = indices.memory_config().buffer_type == ttnn.BufferType.DRAM
    cb = ttnn.CBDescriptor(
        total_size=2 * risc_bytes,
        core_ranges=grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=2 * risc_bytes)],
    )
    xy = []
    for c in cores:
        p = device.worker_core_from_logical_core(c)
        xy.append(p.x | (p.y << 16))
    r0 = grid.ranges()[0]
    lo = device.worker_core_from_logical_core(r0.start)
    hi = device.worker_core_from_logical_core(r0.end)
    common = [indices.buffer_address(), plan_idx.buffer_address(), staged_rows.buffer_address(), kv_rows]
    common += [lo.x, lo.y, hi.x, hi.y] + xy
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]

    def kernel(r, config):
        ct = [r, G, S, topk, max_units, knee_pct, owner_cap, min_count, 0, 0, 1, 2, int(idx_dram)]
        ct += [rows, bins, inbox, lst, risc_bytes, split, spo, BB, cnt, vals]
        return ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct,
            runtime_args=rt,
            common_runtime_args=common,
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[kernel(0, ttnn.ReaderConfigDescriptor()), kernel(1, ttnn.WriterConfigDescriptor())],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(3)],
        cbs=[cb],
    )
    ttnn.generic_op([indices, plan_idx, staged_rows], program)
    return SparseSdpaPlan(plan_idx, staged_rows)


# Plans reused across calls that share their indices (GLM-5.3 shared layers share one dispatch plan's compact indices):
# keyed by the identity of the indices tensor the caller holds for them (kept alive in the entry), a few kept.
_CACHE = {}
_CACHE_MAX = 4
# Measurement: rebuild on every call (a layer that makes the plan for the others pays it in its own time).
_REBUILD = __import__("os").environ.get("SPARSE_SDPA_PLAN_REBUILD", "0") == "1"


_PLAN5 = __import__("os").environ.get("SPARSE_SDPA_PLAN5", "1") == "1"


def cached_sparse_sdpa_plan(key: ttnn.Tensor, indices: ttnn.Tensor, kv_rows: int, grid: ttnn.CoreRangeSet, **kw):
    """sparse_sdpa_plan(indices, kv_rows, grid) once per (key, kv_rows): `key` names the indices (e.g. a dispatch
    plan's compact indices, of which `indices` may be a per-chip slice made per call)."""
    k = (id(key), kv_rows)
    entry = _CACHE.get(k)
    if entry is not None and entry[0] is key and not _REBUILD:
        return entry[1]
    if entry is not None:
        _CACHE.pop(k)[1].deallocate()
    if "SPARSE_SDPA_PLAN_CAP" in __import__("os").environ:  # measurement: rows staged per owner at most
        kw.setdefault("owner_cap", int(__import__("os").environ["SPARSE_SDPA_PLAN_CAP"]))
    plan = (sparse_sdpa_plan5 if _PLAN5 else sparse_sdpa_plan)(indices, kv_rows, grid, **kw)
    if __import__("os").environ.get("SPARSE_SDPA_PLAN_DEBUG") == "1":  # staged fraction of the valid picks per chip
        import torch

        fr = []
        for t in ttnn.get_device_tensors(plan.indices):
            a = ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF
            valid = a != 0xFFFFFFFF
            fr.append(round(float(((a >= 0x80000000) & valid).sum()) / max(1, int(valid.sum())), 3))
        print(f"SPARSE_SDPA_PLAN_DEBUG kv_rows={kv_rows} staged_fraction={fr}")
    _CACHE[k] = (key, plan)
    while len(_CACHE) > _CACHE_MAX:
        old = next(iter(_CACHE))
        _CACHE.pop(old)[1].deallocate()
    return plan


def full_grid(device) -> ttnn.CoreRangeSet:
    g = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])


DM5 = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/dataflow/sparse_sdpa_plan5_dm.cpp"
COMPUTE5 = "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/compute/sparse_sdpa_plan5_compute.cpp"


def sparse_sdpa_plan5(
    indices: ttnn.Tensor,
    kv_rows: int,
    grid: ttnn.CoreRangeSet,
    *,
    knee_pct: int = 60,
    owner_cap: int = 127,
    min_count: int = 2,
) -> SparseSdpaPlan:
    """sparse_sdpa_plan with five workers per core (both data movement RISCs and the three TRISCs); same outputs."""
    device = indices.device()
    S, topk = indices.shape[2], indices.shape[3]
    cores = _cores(grid)
    assert len(grid.ranges()) == 1, "sparse_sdpa_plan needs a rectangular grid"
    G = len(cores)
    assert G <= PAGES
    NWK = 5
    NW = NWK * G
    spo = PAGE_WORDS // NWK  # unused: a core's owners share its page's 127 slots by need
    owner_cap = min(owner_cap, 127)
    split = 1  # units small enough that every worker gets about the same picks (at most one unit more)
    while split < 16 and S * split < 4 * NW and topk % (2 * split * 16) == 0:
        split *= 2
    max_units = -(-(S * split) // NW)
    seg = topk // split
    assert max_units * seg <= 0x10000
    nlkeys = -(-kv_rows // NW)
    assert nlkeys < 0x10000, f"kv_rows {kv_rows} too large to plan on {G} cores"
    sbw = 8
    maxd = 1024
    cnt_stride = _align(nlkeys, 16)
    work_bytes = _align(max(NW, 2 * 16 * 4), 16)
    off = 0
    o_rows = off
    off = _align(off + NWK * max_units * seg * 4)
    o_nv = off
    off = _align(off + NWK * max_units * 4)
    o_bins = off
    off = _align(off + G * NWK * NWK * sbw * 4)  # per worker sub-bins
    mbw = (1 + NWK * (sbw - 2) + 3) // 4 * 4
    block = NWK * mbw * 4  # merged bins one core exchanges with another
    o_merged = off
    off = _align(off + G * block)
    o_inbox = off
    off = _align(off + G * block)
    o_reply = off
    off = _align(off + G * block)
    o_cnt = off
    off = _align(off + NWK * cnt_stride)
    o_dist = off
    off = _align(off + NWK * maxd * 2)
    o_list = off
    off = _align(off + 2 * PAGE_WORDS * 4)
    o_work = off
    off = _align(off + NWK * work_bytes)
    words = off // 4

    shard = ttnn.ShardSpec(grid, [1, words], ttnn.ShardOrientation.ROW_MAJOR)
    scratch_mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
    scratch = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, G, words]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, scratch_mc)
    plan_idx = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, S, topk]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    staged_rows = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, PAGES, PAGE_WORDS]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    idx_dram = indices.memory_config().buffer_type == ttnn.BufferType.DRAM
    xy = []
    for c in cores:
        p = device.worker_core_from_logical_core(c)
        xy.append(p.x | (p.y << 16))
    r0 = grid.ranges()[0]
    lo = device.worker_core_from_logical_core(r0.start)
    hi = device.worker_core_from_logical_core(r0.end)
    common = [scratch.buffer_address(), indices.buffer_address(), plan_idx.buffer_address(), staged_rows.buffer_address()]
    common += [lo.x, lo.y, hi.x, hi.y] + xy
    rt = ttnn.RuntimeArgs()
    for i, c in enumerate(cores):
        rt[c.x][c.y] = [i]

    def ct(role):
        return [role, G, S, topk, split, max_units, knee_pct, owner_cap, min_count, sbw, nlkeys, maxd,
                o_rows, o_nv, o_bins, o_inbox, o_reply, o_cnt, o_dist, o_list, o_work, work_bytes, int(idx_dram),
                spo, cnt_stride, o_merged]

    def kernel(src, role, config):
        return ttnn.KernelDescriptor(
            kernel_source=src,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=grid,
            compile_time_args=ct(role),
            runtime_args=rt,
            common_runtime_args=common,
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel(DM5, 0, ttnn.ReaderConfigDescriptor()),
            kernel(DM5, 1, ttnn.WriterConfigDescriptor()),
            kernel(COMPUTE5, 2, ttnn.ComputeConfigDescriptor()),
        ],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in range(8)],
        cbs=[],
    )
    ttnn.generic_op([indices, scratch, plan_idx, staged_rows], program)
    ttnn.deallocate(scratch)
    return SparseSdpaPlan(plan_idx, staged_rows)

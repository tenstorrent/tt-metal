# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""a58 ring2 MoE block: routed experts balanced over each SP ring, lossless.

Every SP device s holds the expert weights of its own group (global experts 32 s ...) and of the previous device's
group (s - 1 mod SP). Per call, a ring flow over the groups' routed pairs (mhc_kernels/r2_common.hpp) says how many
pairs of each group should run on the next device (the helper); the group's largest experts that fit that share move
there whole (each expert's weights still read by one device only). The same experts compute the same rows; only which device
computes a pair changes (and so the bf16 order of the reduce-scatter's sums).

The routing goes around as a compact table instead of the dense per-device weights: per row and head the top-k
expert ids and their bf16 routing weights (`pack_routing`), all-gathered over SP (every device sees every row's
routing, so the owner and the helper compute the same cuts). Kernels (generic_ops, mhc_kernels/*_r2_*.cpp):
  ring2_index: scan (per head and token chunk: counts per local slot and per group, tile prefixes, token lists of the
    64 local slots), gather (the plan, then per local expert its token list within its range -> x_row_index, and the
    info table: counts, skips, dense y bases, cuts);
  expert_kernel.routed_experts with info (dense y rows);
  ring2_combine: W @ Y per token tile from the compact routing (compute_combine_dense.cpp).
"""

from __future__ import annotations

import os
import zlib

import torch
import ttnn

from .mhc_mix import KERNEL_DIR, TILE, _plan, _work_defines

SLOTS = 64  # local slots per head: 32 own experts, 32 of the previous SP device's group
ROW_WORDS = 128
_PROGRAMS: dict = {}
F32_TILE, BF16_TILE = TILE * TILE * 4, TILE * TILE * 2


def layout(hl: int) -> dict:
    g2 = hl * SLOTS
    return {"g2": g2, "counts": 0, "skip": g2, "base": 2 * g2, "cuts": 3 * g2, "words": (3 * g2 + 8 + 15) // 16 * 16}


def _u32(device, shape) -> ttnn.Tensor:
    return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device,
                                          ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip


def _geometry(device, hl: int, n: int):
    grid = device.compute_with_storage_grid_size()
    ncores = grid.x * grid.y
    t = n // TILE
    p = max(1, min(t, ncores // hl))
    base, rem = divmod(t, p)
    ntmax = base + (1 if rem else 0)
    return grid, ncores, t, p, ntmax * TILE, ntmax


def _cb(cores, index, nbytes, dtype=ttnn.uint32, page=None):
    nbytes = (nbytes + 63) // 64 * 64
    return ttnn.CBDescriptor(total_size=nbytes, core_ranges=cores, format_descriptors=[
        ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page or nbytes)])  # fmt: skip


def supported(device, hl: int, n: int, sp: int, top_k: int) -> bool:
    grid, ncores, t, p, lmax, _ = _geometry(device, hl, n)
    return n % TILE == 0 and sp == 8 and top_k <= 16 and hl * p <= ncores and ncores >= 8


def device_info(layout_, ) -> ttnn.Tensor:
    """Per device [1, 32] uint32: word 0 = the device's index along SP."""
    dev, sp, sa = layout_.mesh_device, layout_.sp, layout_.sp_axis
    t = torch.zeros(sp, 32, dtype=torch.int32)
    t[:, 0] = torch.arange(sp)
    dims = [None, None]
    dims[sa] = 0
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims))  # fmt: skip


def _heads(r2_all: ttnn.Tensor, top_k: int) -> tuple[int, int]:
    """(hl, pack1) of a packed routing tensor: [1, hl, n, 2k] (ids and weights in one tile column) or [1, 2 hl, n, k]."""
    pack1 = r2_all.shape[-1] == 2 * top_k
    return (r2_all.shape[1] if pack1 else r2_all.shape[1] // 2), int(pack1)


# a67: the scan / combine readers' per-pair loops on 32-bit words through non-volatile pointers (the same entries,
# lists and rows in the same order: bit-identical). MAGI2_R2_FAST=0: the a58 loops. "cdiag": the combine compute's
# diagnostics (tests only, wrong results): 2 = no tilize / matmul.
FAST = {"on": os.environ.get("MAGI2_R2_FAST", "0") == "1", "cdiag": 0}


def _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp, pack1=0):
    return [("R2_FAST", "1" if FAST["on"] else "0"), ("R2_PACK1", str(pack1)), ("IX_HL", str(hl)), ("IX_N", str(n)), ("IX_T", str(t)), ("IX_P", str(p)), ("IX_LMAX", str(lmax)),
            ("IX_NTMAX", str(ntmax)), ("IX_GRID_Y", str(grid.y)), ("R2_K", str(top_k)), ("R2_SP", str(sp)),
            ("EX_FENCE", "1")]  # fmt: skip


def ring2_index(r2_all: ttnn.Tensor, dev_info: ttnn.Tensor, top_k: int, sp: int, balance: bool = True,
                soff: bool = False):  # fmt: skip
    """r2_all [1, 2 hl, n, 32] bf16 TILE (ids | weights, all rows) -> (x_row_index [1, hl * 64 * n], info, tables).
    a70 `soff`: also per local expert the entries of its list before each SP shard boundary ([1, hl * 64 * 16]
    uint32, words 0 .. sp; written for the experts with rows here only), appended to the tables."""
    device = r2_all.device()
    (hl, pack1), n = _heads(r2_all, top_k), r2_all.shape[2]
    grid, ncores, t, p, lmax, ntmax = _geometry(device, hl, n)
    lay = layout(hl)
    g2 = lay["g2"]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    cnt = _u32(device, [hl * p, ROW_WORDS])
    ltab = _u32(device, [hl * t, ROW_WORDS])
    lists = _u32(device, [hl * p * SLOTS, lmax // 2])  # uint16 token offsets, LMAX per page
    xri = _u32(device, [1, g2 * n])
    info = _u32(device, [1, lay["words"]])
    # a70 s23 soff 2 (moe_ring.py): 32 words per expert, the half-shard boundaries (the backward half of shard s starts
    # rf rows in: ceil(TS / 2) token tiles)
    sow = 32 if soff == 2 else 16
    rf = ((n // sp // TILE) + 1) // 2 * TILE
    so = _u32(device, [1, g2 * sow]) if soff else None
    defines = _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp, pack1) + [
        ("R2_UNIT_CORES", str(ncores - 1)), ("R2_BALANCE", "1" if balance else "0"),
        ("R2_SOFF", str(int(soff))), ("R2_RF", str(rf))]  # fmt: skip
    acc = lambda x: ttnn.TensorAccessorArgs(x).get_compile_time_args()  # noqa: E731
    key = ("r2idx", id(device), hl, n, t, p, lmax, grid.x, grid.y, top_k, sp, balance, pack1, FAST["on"], soff,
           repr([str(x.memory_config()) for x in (r2_all, dev_info)]))  # fmt: skip
    hit = _PROGRAMS.get(key)
    if hit is None:
        scan = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_r2_scan.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + acc(r2_all) + acc(cnt) + acc(ltab) + acc(lists) + acc(dev_info),
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(),
            defines=defines)  # fmt: skip
        scan_cbs = [_cb(cores, 0, 4 * BF16_TILE), _cb(cores, 1, SLOTS * lmax * 2),
                    _cb(cores, 2, (1 + ntmax) * ROW_WORDS * 4 + 128)]  # fmt: skip
        gather = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_r2_gather.cpp"), core_ranges=cores,
            compile_time_args=[0, 1, 2] + acc(cnt) + acc(ltab) + acc(lists) + acc(xri) + acc(info) + acc(dev_info)
            + (acc(so) if soff else []),
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[0] * (7 if soff else 6),
            config=ttnn.ReaderConfigDescriptor(), defines=defines)  # fmt: skip
        gather_cbs = [_cb(cores, 0, (hl * p + 2 * hl) * ROW_WORDS * 4 + 128), _cb(cores, 1, p * lmax * 2),
                      _cb(cores, 2, max(n, lay["words"]) * 4 + 64)] + ([_cb(cores, 3, sow * 4)] if soff else [])  # fmt: skip
        base = zlib.crc32(repr(key[:1] + key[2:]).encode())
        hit = _PROGRAMS[key] = (scan, scan_cbs, base | (0x6D686331 << 32), gather, gather_cbs,
                                base | (0x6D686332 << 32))  # fmt: skip
    scan, scan_cbs, scan_hash, gather, gather_cbs, gather_hash = hit
    scan.common_runtime_args = [r2_all.buffer_address(), cnt.buffer_address(), ltab.buffer_address(),
                                lists.buffer_address(), dev_info.buffer_address()]  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[scan], semaphores=[], cbs=scan_cbs)
    program.custom_program_hash = scan_hash
    ttnn.generic_op([r2_all, dev_info, cnt, ltab, lists], program)
    gather.common_runtime_args = [cnt.buffer_address(), ltab.buffer_address(), lists.buffer_address(),
                                  xri.buffer_address(), info.buffer_address(), dev_info.buffer_address()] + (
                                      [so.buffer_address()] if soff else [])  # fmt: skip
    program = ttnn.ProgramDescriptor(kernels=[gather], semaphores=[], cbs=gather_cbs)
    program.custom_program_hash = gather_hash
    ttnn.generic_op([cnt, ltab, lists, dev_info, xri, info] + ([so] if soff else []), program)
    ttnn.deallocate(lists)
    return xri, info, (cnt, ltab, p) + ((so,) if soff else ())


CC_XRM, CC_W, CC_META, CC_SCR, CC_X, CC_OUT = 0, 1, 2, 3, 4, 16


def ring2_combine(y: ttnn.Tensor, r2_all: ttnn.Tensor, tables, info: ttnn.Tensor, slots: int, top_k: int,
                  sp: int) -> ttnn.Tensor:  # fmt: skip
    """sum over the pairs this device computed of weight * y row -> [1, 1, hl * n, d] bf16 TILE (fp32 W @ Y)."""
    cnt, ltab, p = tables[:3]
    d = y.shape[-1]
    (hl, pack1), n = _heads(r2_all, top_k), r2_all.shape[2]
    device = y.device()
    grid, ncores, t, p2, lmax, ntmax = _geometry(device, hl, n)
    assert p2 == p
    t_rows = hl * n
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, t_rows, d]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [y, r2_all, cnt, ltab, info, out]
    lay = layout(hl)
    key = ("r2comb", id(device), y.shape[0], d, hl, n, p, slots, top_k, sp, pack1, FAST["on"], FAST["cdiag"], repr([str(x.memory_config()) for x in io]))
    hit = _PROGRAMS.get(key)
    if hit is None:
        total, dt = t_rows // TILE, d // TILE
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + _defines(hl, n, t, p, lmax, ntmax, grid, top_k, sp, pack1) + [
            ("EX_SLOTS", str(slots)), ("EX_DZERO", "1"), ("CDIAG", str(FAST["cdiag"])), ("CZERO_REFRESH", "1")]  # fmt: skip

        def cb(index, pages, dtype, page):
            return ttnn.CBDescriptor(total_size=pages * page, core_ranges=cores, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)])  # fmt: skip

        scr = 2 * (2 * BF16_TILE + ROW_WORDS * 4) + max(d * 2, F32_TILE) + 3 * 32 * slots * 4 + p * ROW_WORDS * 4
        scr += lay["words"] * 4 + 128
        cbs = [
            cb(CC_XRM, 2 * slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_W, 2 * slots, ttnn.float32, F32_TILE),
            cb(CC_META, 2, ttnn.uint32, 64),
            cb(CC_SCR, 1, ttnn.uint32, (scr + 63) // 64 * 64),
            cb(CC_X, slots * dt, ttnn.bfloat16, BF16_TILE),
            cb(CC_OUT, 2 * dt, ttnn.bfloat16, BF16_TILE),
        ]
        acc = lambda x: ttnn.TensorAccessorArgs(x).get_compile_time_args()  # noqa: E731
        reader_ct = [CC_XRM, CC_W, CC_META, CC_SCR, dt, y.shape[0]] + acc(y) + acc(r2_all) + acc(cnt) + acc(ltab)
        reader_ct += acc(info)
        writer_ct = [CC_OUT, dt, 1] + acc(out)
        compute_ct = [CC_XRM, CC_W, CC_META, CC_X, CC_OUT, dt]
        compute_cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        kernels = [
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "reader_r2_combine.cpp"), core_ranges=cores,
                                  compile_time_args=reader_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0] * 5, config=ttnn.ReaderConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "writer_mhc_mix.cpp"), core_ranges=cores,
                                  compile_time_args=writer_ct, runtime_args=ttnn.RuntimeArgs(),
                                  common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(), defines=defines),
            ttnn.KernelDescriptor(kernel_source=os.path.join(KERNEL_DIR, "compute_combine_dense.cpp"),
                                  core_ranges=cores, compile_time_args=compute_ct, runtime_args=ttnn.RuntimeArgs(),
                                  config=compute_cfg, defines=defines),
        ]  # fmt: skip
        phash = zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686333 << 32)
        hit = _PROGRAMS[key] = (kernels, cbs, phash)
    kernels, cbs, phash = hit
    kernels[0].common_runtime_args = [y.buffer_address(), r2_all.buffer_address(), cnt.buffer_address(),
                                      ltab.buffer_address(), info.buffer_address()]  # fmt: skip
    kernels[1].common_runtime_args = [out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def rm4_tiles(x: ttnn.Tensor) -> ttnn.Tensor:
    """a67: x [1, hl, R, 256] bf16 TILE -> [1, hl, 8 R, 32] bf16 TILE whose 2 KB pages hold x's rows row-major, 4 per
    page (page t * 8 + p = rows 4 p .. 4 p + 3 of tile-row t): a tile all-gather of it along dim 2 moves whole pages in
    device order, so the gathered pages are the gathered rows row-major, 4 per page (mhc_kernels/reader_a67_rm4.cpp).
    Data movement only."""
    from .mhc_mix import _plan, _work_defines

    _, hl, r, d = x.shape
    assert d == 256 and r % TILE == 0 and x.layout == ttnn.TILE_LAYOUT and x.dtype == ttnn.bfloat16, (x.shape, x.layout)
    device = x.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, hl, 8 * r, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [x, out]
    total, dt = hl * r // TILE, d // TILE
    key = ("rm4", id(device), total, dt, repr([str(t.memory_config()) for t in io]))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        acc = lambda t: ttnn.TensorAccessorArgs(t).get_compile_time_args()  # noqa: E731
        kern = [ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_a67_rm4.cpp"), core_ranges=cores,
            compile_time_args=[0, dt] + acc(x) + acc(out), runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0] * 2, config=cfg(),
            defines=_work_defines(total, grid) + [("EX_FENCE", "1"), ("A67_RISC", str(i))])
            for i, cfg in enumerate((ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor))]  # fmt: skip
        cbs = [_cb(cores, 0, 6 * dt * BF16_TILE)]
        hit = _PROGRAMS[key] = (kern, cbs, zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686335 << 32))
    kern, cbs, phash = hit
    for k in kern:
        k.common_runtime_args = [x.buffer_address(), out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=kern, semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def y_rows(hl: int, n: int, top_k: int) -> int:
    """Rows of the dense y: at most every (head, row) pair of the device's two groups (top_k per row and head)."""
    return hl * n * top_k + 64


PACK = {"one": os.environ.get("MAGI2_MOE_R2_PACK1", "1") == "1",  # ids and weights in one tile column (half the bytes)
        "kernel": os.environ.get("MAGI2_MOE_R2_PACKK", "1") == "1",  # one data-movement kernel (pack_kernel)
        "round": int(os.environ.get("MAGI2_MOE_R2_ROUND", "1"))}  # fp32 -> bf16: 1 nearest even, 0 truncate


def pack_kernel(indices: ttnn.Tensor, weights: ttnn.Tensor, round_mode: int | None = None) -> ttnn.Tensor:
    """pack_routing's one-column result [1, hl, R, 2k] bf16 TILE as one generic_op (mhc_kernels/reader_r2_pack.cpp)."""
    _, hl, r, k = indices.shape
    e = weights.shape[-1]
    idx32 = indices.dtype in (ttnn.uint32, ttnn.int32)
    assert (indices.dtype == ttnn.uint16 or idx32) and indices.layout == ttnn.TILE_LAYOUT and \
        weights.dtype == ttnn.float32 and weights.layout == ttnn.TILE_LAYOUT, (indices.dtype, indices.layout, weights.dtype, weights.layout)
    assert r % TILE == 0 and e % TILE == 0 and 2 * k <= 16, (r, e, k)
    rm = PACK["round"] if round_mode is None else round_mode
    device = indices.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, hl, r, 2 * k]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
    io = [indices, weights, out]
    total, et = hl * r // TILE, e // TILE
    key = ("r2pack", id(device), total, et, k, rm, idx32, repr([str(x.memory_config()) for x in io]))
    hit = _PROGRAMS.get(key)
    if hit is None:
        grid = device.compute_with_storage_grid_size()
        _, cores = _plan(total, grid)
        defines = _work_defines(total, grid) + [("R2_K", str(k)), ("R2_ROUND", str(rm)), ("EX_FENCE", "1"),
                                                ("R2_IDX32", "1" if idx32 else "0")]
        acc = lambda x: ttnn.TensorAccessorArgs(x).get_compile_time_args()  # noqa: E731
        kern = ttnn.KernelDescriptor(
            kernel_source=os.path.join(KERNEL_DIR, "reader_r2_pack.cpp"), core_ranges=cores,
            compile_time_args=[0, et] + acc(indices) + acc(weights) + acc(out), runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[0] * 3, config=ttnn.ReaderConfigDescriptor(), defines=defines)  # fmt: skip
        cbs = [_cb(cores, 0, 2 * (F32_TILE + et * F32_TILE) + 2 * BF16_TILE)]
        hit = _PROGRAMS[key] = (kern, cbs, zlib.crc32(repr(key[:1] + key[2:]).encode()) | (0x6D686334 << 32))
    kern, cbs, phash = hit
    kern.common_runtime_args = [indices.buffer_address(), weights.buffer_address(), out.buffer_address()]
    program = ttnn.ProgramDescriptor(kernels=[kern], semaphores=[], cbs=cbs)
    program.custom_program_hash = phash
    return ttnn.generic_op(io, program)


def pack_routing(indices: ttnn.Tensor, weights: ttnn.Tensor) -> ttnn.Tensor:
    """indices [1, hl, R, k] uint16 TILE (ttnn.topk), weights [1, hl, R, E] fp32 (dense routing weights) -> [1, 2 hl,
    R, k] bf16 TILE: the ids (exact integers) and bf16 of their weights (the values the dense path all-to-alls)."""
    if PACK.get("check"):  # tests: the kernel (both roundings) vs the ttnn ops, bitwise on device 0
        PACK["check_dtypes"] = (str(indices.dtype), str(indices.layout), str(weights.dtype), str(weights.layout))
        ref = ttnn.to_torch(ttnn.get_device_tensors(pack_routing_ops(indices, weights))[0]).view(torch.int16)
        for rm in (1, 0):
            got = ttnn.to_torch(ttnn.get_device_tensors(pack_kernel(indices, weights, rm))[0]).view(torch.int16)
            PACK.setdefault("check_log", []).append((rm, bool(torch.equal(got, ref)), int((got != ref).sum())))
    if PACK["one"] and PACK["kernel"]:
        try:
            return pack_kernel(indices, weights)
        except Exception as e:  # noqa: BLE001 - any rejection: the ttnn ops from then on
            PACK["kernel"] = False
            from loguru import logger

            logger.warning(f"ring2 pack kernel failed, using ttnn ops: {type(e).__name__}: {e}")
    return pack_routing_ops(indices, weights)


def pack_routing_ops(indices: ttnn.Tensor, weights: ttnn.Tensor) -> ttnn.Tensor:
    """pack_routing by ttnn ops (typecast, gather, typecast, concat)."""
    try:
        ids = ttnn.typecast(indices, ttnn.bfloat16)
    except RuntimeError:  # uint16 -> bf16 not supported: through uint32 / fp32 (exact for ids < 2^24)
        ids = ttnn.typecast(ttnn.typecast(ttnn.typecast(indices, ttnn.uint32), ttnn.float32), ttnn.bfloat16)
    w =ttnn.typecast(ttnn.gather(weights, -1, index=indices), ttnn.bfloat16)
    out = None
    if PACK["one"]:
        try:
            out = ttnn.concat([ids, w], dim=-1)  # [1, hl, R, 2k]
        except RuntimeError:
            PACK["one"] = False
    if out is None:
        out = ttnn.concat([ids, w], dim=1)
    ttnn.deallocate(ids)
    ttnn.deallocate(w)
    return out


def prev_group_weights(layout_, w: ttnn.Tensor, hl: int, ec: int, d: int) -> ttnn.Tensor:
    """w [hl, ec * d, I] row-major per device (this device's group) -> the previous SP device's [hl, ec * d, I]: an
    all-gather over SP, then each device's rows picked by an embedding with per-device row ids (exact copies)."""
    from . import layers_magi2 as lm

    dev, sp, sa = layout_.mesh_device, layout_.sp, layout_.sp_axis
    inter = w.shape[-1]
    g = lm.all_gather(layout_.ccl_manager, ttnn.reshape(w, [1, hl, ec * d, inter]), dim=2, mesh_axis=sa)
    table = ttnn.reshape(g, [hl * sp * ec * d, inter])
    ids = torch.zeros(sp, hl * ec * d, dtype=torch.int32)
    r = torch.arange(ec * d)
    for s in range(sp):
        q = (s + sp - 1) % sp
        for h in range(hl):
            ids[s, h * ec * d:(h + 1) * ec * d] = h * sp * ec * d + q * ec * d + r
    dims = [None, None]
    dims[sa] = 0
    idx = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG,
                          mesh_mapper=ttnn.ShardTensor2dMesh(dev, mesh_shape=tuple(dev.shape), dims=dims))  # fmt: skip
    out = ttnn.embedding(idx, table, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
    ttnn.deallocate(g)
    ttnn.deallocate(idx)
    return ttnn.reshape(out, [hl, ec * d, inter])

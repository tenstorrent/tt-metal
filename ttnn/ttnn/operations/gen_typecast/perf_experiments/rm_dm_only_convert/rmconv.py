# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""rm_dm_only_convert: bf16 -> uint8 ROW_MAJOR typecast with NO compute kernel (data-movement RISCs only).

Variants (string):
  one:R:N[:mode]   one full read->convert->write kernel per core on RISCV_R with NOC_N, other RISC idle
  dual[:mode]      two full pipelines per core: RISCV_1/NOC_0 (first half of the core's rows, loads the LUT)
                   and RISCV_0/NOC_1 (second half, waits for the LUT)
  rw:r|w[:mode]    reader RISCV_1/NOC_0 + writer RISCV_0/NOC_1 sharing a block ring; convert on reader (r) or writer (w)
  mode = lut (64 KiB table in L1) | int (exact integer re-implementation). Default lut.
Knobs: RPB rows per block, NBUF ring depth (full roles: 2).
"""
from pathlib import Path

import importlib as _importlib_t

torch = _importlib_t.import_module("torch")  # experiment bench, not ttnn package code
import ttnn

KDIR = Path(__file__).parent / "kernels"
LUT_FILE = Path(__file__).parent / "lut_bf16_u8.bin"
LUT_PAGE = 2048
RPB = 170  # tuned on F322 (150-170 best; 128: +6%, 190+: +12-20%)
RING_SLOT_CAP = 128 * 1024
NBUF = 2  # ring slots per ring (rw roles: 1 block of reads in flight)
LAG_FREE = int(__import__("os").environ.get("RC_LAG_FREE", "0"))
CONV_ONLY = int(__import__("os").environ.get("RC_CONV_ONLY", "0"))
PER_RUN = int(__import__("os").environ.get("RC_PER_RUN", "1"))

CB_RING_A, CB_RING_B, CB_LUT, CB_SYNC = 0, 1, 2, 3

_lut_cache = {}


def lut_tensor(device, window=False):
    key = (device.id(), window)
    if key not in _lut_cache:
        import numpy as np

        lut = torch.from_numpy(np.fromfile(LUT_FILE, dtype=np.uint8).copy())
        assert lut.numel() == 65536
        if window:
            # 4 KiB window table: W[s*2048 + idx] = LUT[(s << 15) | (0x3f80 + idx)], idx < 1920; the full table is 0
            # outside these exponents (asserted), so cvt_win reproduces it exactly
            h = torch.arange(65536)
            e = (h >> 7) & 0xFF
            assert torch.all(lut[(e < 127) | (e > 141)] == 0)
            w = torch.zeros(4096, dtype=torch.uint8)
            for sgn in (0, 1):
                w[sgn * 2048 : sgn * 2048 + 1920] = lut[(sgn << 15) + 0x3F80 : (sgn << 15) + 0x3F80 + 1920]
            lut = w
        _lut_cache[key] = ttnn.from_torch(
            lut.reshape(lut.numel() // LUT_PAGE, LUT_PAGE),
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _lut_cache[key]


def _dm(proc, noc):
    return ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0 if proc == 0 else ttnn.DataMovementProcessor.RISCV_1,
        noc=ttnn.NOC.NOC_0 if noc == 0 else ttnn.NOC.NOC_1,
    )


def descriptor(inp, out, lut, variant, rpb=None, nbuf=None, scratch=None, token=0):
    rpb = rpb or RPB
    nbuf = nbuf or NBUF
    parts = variant.split(":")
    kind = parts[0]
    mode = 0
    if parts[-1] in ("lut", "int", "nop", "spin", "lut4", "win"):
        mode = {"lut": 0, "int": 1, "nop": 2, "spin": 3, "lut4": 4, "win": 5}[parts[-1]]
        parts = parts[:-1]
    device = inp.device()
    W = inp.shape[-1]
    num_rows = inp.buffer_num_pages()
    assert num_rows == out.buffer_num_pages()
    in_slot = inp.buffer_aligned_page_size()
    out_slot = out.buffer_aligned_page_size()
    assert out_slot <= in_slot
    grid = device.compute_with_storage_grid_size()
    (_, all_cores, g1, g2, r1, r2) = ttnn.split_work_to_cores(grid, num_rows, row_wise=True)
    ranges = []
    s = 0
    for grp, cnt in ((g1, r1), (g2, r2)):
        if cnt == 0 or grp.num_cores() == 0:
            continue
        for c in ttnn.corerange_to_cores(grp, row_wise=True):
            ranges.append((c, s, cnt))
            s += cnt
    assert s == num_rows
    max_rows = max(r for (_, _, r) in ranges)
    # L1 cap: one ring slot at most RING_SLOT_CAP bytes (wide rows), at least one row
    rpb_eff = max(1, min(rpb, max_rows, RING_SLOT_CAP // in_slot))
    block_bytes = rpb_eff * in_slot

    def cb(idx, total, page):
        return ttnn.CBDescriptor(
            total_size=total,
            core_ranges=all_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.uint8, page_size=page)],
        )

    src_ct = list(ttnn.TensorAccessorArgs(inp).get_compile_time_args())
    dst_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    lut_ct = list(ttnn.TensorAccessorArgs(lut).get_compile_time_args())
    common = [inp.buffer_address(), out.buffer_address(), lut.buffer_address()]

    def kernel(proc, noc, cb_ring, role, conv_here, lut_role, rt, split=0):
        ct = [
            in_slot,
            out_slot,
            W,
            rpb_eff,
            nbuf,
            cb_ring,
            CB_LUT,
            mode,
            role,
            conv_here,
            lut_role,
            LUT_PAGE,
            lut.buffer_num_pages(),
            CB_SYNC,
            PER_RUN,
            CONV_ONLY,
            split,
            LAG_FREE,
        ]
        return ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "rmconv.cpp"),
            core_ranges=all_cores,
            compile_time_args=ct + src_ct + dst_ct + lut_ct,
            runtime_args=rt,
            common_runtime_args=common,
            config=_dm(proc, noc),
            defines=([("RC_ZONES", "1")] if __import__("os").environ.get("RC_ZONES") else [])
            + ([("RC_EP", "1")] if __import__("os").environ.get("RC_EP") else []),  # Perf 2 coordinator: endpoint split
        )

    lut_cb = cb(CB_LUT, 65536, 65536)
    ring_total = nbuf * block_bytes + 64
    kernels, cbs = [], []
    lut_role_main = 1 if mode in (0, 4) else 0  # nop/int: no LUT
    if kind == "one":
        proc, noc = int(parts[1]), int(parts[2])
        rt = ttnn.RuntimeArgs()
        for c, st, n in ranges:
            rt[c.x][c.y] = [st, n]
        kernels.append(kernel(proc, noc, CB_RING_A, 0, 1, lut_role_main, rt))
        cbs.append(cb(CB_RING_A, ring_total, ring_total))
    elif kind in ("dual", "dualx"):
        # dual: RISCV_1 on NOC_0 (loads the LUT), RISCV_0 on NOC_1; dualx: the NoCs swapped.
        # parts[1] (optional) = per-mille of each core's rows given to RISCV_1 (default 500).
        frac = int(parts[1]) if len(parts) > 1 else 500
        rta, rtb = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, st, n in ranges:
            h = (n * frac + 500) // 1000
            rta[c.x][c.y] = [st, h]
            rtb[c.x][c.y] = [st + h, n - h]
        na, nb_ = (0, 1) if kind == "dual" else (1, 0)
        kernels.append(kernel(1, na, CB_RING_A, 0, 1, lut_role_main, rta))
        kernels.append(kernel(0, nb_, CB_RING_B, 0, 1, 2 if mode in (0, 4) else 0, rtb))
        cbs.append(cb(CB_RING_A, ring_total, ring_total))
        cbs.append(cb(CB_RING_B, ring_total, ring_total))
    elif kind == "rw":
        # rw:r / rw:w: reader RISCV_1/NOC_0 reads every row, writer RISCV_0/NOC_1 writes every row; the convert
        # runs on the reader (r), on the writer (w), or alternates by block (s: reader even, writer odd).
        how = parts[1]
        conv_r = 1 if how in ("r", "s", "h") else 0
        conv_w = 1 if how in ("w", "s", "h") else 0
        split = {"s": 1, "h": 2}.get(how, 0)
        rt = ttnn.RuntimeArgs()
        for c, st, n in ranges:
            rt[c.x][c.y] = [st, n]
        lr_r = lut_role_main if conv_r else 0
        lr_w = (2 if conv_r else lut_role_main) if (conv_w and mode in (0, 4)) else 0
        kernels.append(kernel(1, 0, CB_RING_A, 1, conv_r, lr_r, rt, split))
        kernels.append(kernel(0, 1, CB_RING_A, 2, conv_w, lr_w, rt, split))
        cbs.append(cb(CB_RING_A, ring_total, ring_total))
        cbs.append(cb(CB_SYNC, nbuf * 16, 16))
    elif kind == "trisc":
        # reader RISCV_1/NOC_0 reads (+LUT), the 3 TRISCs convert a third of each block each, writer RISCV_0/NOC_1
        # writes. Ring, LUT and flags in the host-allocated L1 scratch (same offset on every core).
        assert scratch is not None
        base = (scratch.buffer_address() + 63) & ~63
        flags_addr, lut_l1, ring_l1 = base, base + 128, base + 128 + 65536
        common_t = common + [flags_addr, token, ring_l1, lut_l1]
        rt = ttnn.RuntimeArgs()
        trt = ttnn.RuntimeArgs()
        for c, st, n in ranges:
            rt[c.x][c.y] = [st, n]
            trt[c.x][c.y] = [n]
        t_int = 1 if mode == 1 else (2 if mode == 5 else 0)
        k_r = kernel(1, 0, CB_RING_A, 5, 0, 0 if t_int == 1 else 1, rt)
        k_w = kernel(0, 1, CB_RING_A, 6, 0, 0, rt)
        k_r.common_runtime_args = common_t
        k_w.common_runtime_args = common_t
        k_t = ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "rmconv_trisc.cpp"),
            core_ranges=all_cores,
            compile_time_args=[
                in_slot,
                out_slot,
                rpb_eff,
                nbuf,
                1 if variant.endswith(":nop") else (2 if variant.endswith(":spin") else 0),
                t_int,
            ],
            runtime_args=trt,
            common_runtime_args=[ring_l1, lut_l1, flags_addr, token],
            config=ttnn.ComputeConfigDescriptor(),
        )
        kernels += [k_r, k_w, k_t]
        cbs.append(cb(CB_RING_A, 64, 64))  # unused placeholder (kernels index it at compile time)
        mode = -1  # LUT lives in the scratch, no LUT CB
    else:
        raise ValueError(variant)
    if mode in (0, 4):
        cbs.append(lut_cb)
    if kind == "trisc":
        cbs.append(lut_cb if False else cb(CB_LUT, 64, 64))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


_prog_cache = {}


def rmconv(inp, dtype, variant, rpb=None, nbuf=None):
    assert inp.dtype == ttnn.bfloat16 and dtype == ttnn.uint8 and inp.layout == ttnn.ROW_MAJOR_LAYOUT
    device = inp.device()
    out = ttnn.allocate_tensor_on_device(inp.shape, dtype, inp.layout, device, inp.memory_config())
    lut = lut_tensor(device, window=variant.endswith(":win"))
    key = (tuple(inp.shape), variant, rpb, nbuf)
    global _token
    _token = (_token + 1) & 0xFFFF
    scratch = None
    if variant.startswith("trisc"):
        scratch = scratch_tensor(device, rpb or RPB, nbuf or NBUF, inp.buffer_aligned_page_size())
    pd = _prog_cache.get(key)
    if pd is None:
        pd = descriptor(inp, out, lut, variant, rpb, nbuf, scratch, _token)
        _prog_cache[key] = pd
    else:
        addrs = [inp.buffer_address(), out.buffer_address(), lut.buffer_address()]
        if variant.startswith("trisc"):
            for k in pd.kernels[:2]:
                ca = list(k.common_runtime_args)
                k.common_runtime_args = addrs + [ca[3], _token, ca[5], ca[6]]
            ca = list(pd.kernels[2].common_runtime_args)
            pd.kernels[2].common_runtime_args = ca[:3] + [_token]
        else:
            for k in pd.kernels:
                k.common_runtime_args = addrs
    return ttnn.generic_op([inp, out], pd)


_token = 0
_scratch = {}


def scratch_tensor(device, rpb, nbuf, in_slot):
    """L1 height-sharded scratch, one shard per worker core: flags (128 B) + LUT (64 KiB) + ring, +64 B alignment."""
    key = (device.id(), rpb, nbuf, in_slot)
    if key not in _scratch:
        g = device.compute_with_storage_grid_size()
        ncores = g.x * g.y
        need = 64 + 128 + 65536 + nbuf * rpb * in_slot
        rows = (need + 4095) // 4096
        shard = ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))]),
            [rows, 1024],
            ttnn.ShardOrientation.ROW_MAJOR,
        )
        mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard)
        _scratch[key] = ttnn.allocate_tensor_on_device(
            ttnn.Shape([ncores * rows, 1024]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, device, mem
        )
    return _scratch[key]

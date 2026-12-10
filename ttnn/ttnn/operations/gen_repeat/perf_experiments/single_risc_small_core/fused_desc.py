# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Perf experiment single_risc_small_core: page_replicate descriptor with a FUSED one-RISC kernel.

Env knobs (read at build time; the bench runs one setting per process):
  SR_MODE   base   : the op's reader + writer (unchanged)
            n      : fused kernel on NCRISC (RISCV_1), BRISC not launched              (variant a)
            b      : fused kernel on BRISC (RISCV_0), NCRISC not launched              (variant b)
            n_eb   : fused on NCRISC + an empty BRISC kernel (second-kernel launch cost, variant c)
            split  : fused on both RISCs, each half of the core's units                (variant d)
  SR_NOC    0 / 1 : NoC of a single fused kernel (default: the RISC's default NoC)
  SR_MAXK   hybrid: fused only on cores whose page_count <= k, the reader + writer elsewhere (default: all)
"""
from __future__ import annotations

import os
from pathlib import Path

import ttnn
from ttnn.operations.gen_repeat import gen_repeat_program_descriptor as gd

KDIR = Path(__file__).parent / "kernels"
FUSED = str(KDIR / "gen_repeat_page_fused.cpp")
EMPTY = str(KDIR / "gen_repeat_empty.cpp")


def _cfg(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc, noc_mode=ttnn.NOC_MODE.DM_DEDICATED_NOC)


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def build(plan, input_tensor, output_tensor):
    mode = os.environ.get("SR_MODE", "base")
    if mode == "base":
        return gd._build_page_descriptor(plan, input_tensor, output_tensor)
    maxk = os.environ.get("SR_MAXK")
    fused_ranges = [r for r in plan.core_ranges if maxk is None or r[4] <= int(maxk)]
    other_ranges = [r for r in plan.core_ranges if not (maxk is None or r[4] <= int(maxk))]
    parts = 2 if mode == "split" else 1
    set_bytes = plan.block_pages * plan.slot_bytes
    region_bytes = plan.buffer_depth * set_bytes
    cb = ttnn.CBDescriptor(
        total_size=max(parts * region_bytes, region_bytes),
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=gd.CB_PAGES, data_format=output_tensor.dtype, page_size=plan.slot_bytes
            )
        ],
    )
    out_dims = [d * r for d, r in plan.dims]
    strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    dim_args = []
    for (d, r), stride in zip(plan.dims, strides):
        dim_args.extend([d, r, stride, d * stride])
    common = [input_tensor.buffer_address(), output_tensor.buffer_address(), plan.rep_total] + dim_args
    acc = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    acc += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    fused_cores = _crs([r[0] for r in fused_ranges])
    host_decomp = os.environ.get("SR_HOST_DECOMP") == "1"
    kernels = []
    if mode in ("n", "n_eb"):
        procs = [(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1)]
    elif mode == "b":
        procs = [(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0)]
    else:
        procs = [
            (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            (ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        ]
        if os.environ.get("SR_SPLIT_FIRST") == "n":
            procs.reverse()
    if parts == 1 and os.environ.get("SR_NOC") is not None:
        procs = [(procs[0][0], ttnn.NOC.NOC_1 if os.environ["SR_NOC"] == "1" else ttnn.NOC.NOC_0)]
    for part, (proc, noc) in enumerate(procs):
        ct = [
            gd.CB_PAGES,
            plan.block_pages,
            plan.x_page_size,
            plan.x_page_bytes,
            plan.slot_bytes,
            plan.rep_w // plan.write_reps,
            plan.widen_by_noc,
            plan.x_row_pages,
            plan.x_seg_bytes,
            plan.x_seg_stride,
            plan.out_row_pages,
            plan.out_seg_bytes,
            plan.out_seg_stride,
            plan.out_page_size,
            plan.out_page_bytes,
            len(plan.dims),
            plan.write_reps,
            plan.buffer_depth,
            part * region_bytes,
        ] + acc
        rt = ttnn.RuntimeArgs()
        live = []
        for core, unit_first, unit_count, _pf, _pc in fused_ranges:
            uf, uc = piece(unit_first, unit_count, part, parts, proc)
            if uc == 0:
                rt[core.x][core.y] = [0, 0, 0, 0]
                continue
            live.append(core)
            pf = uf // plan.rep_total
            pc = (uf + uc - 1) // plan.rep_total - pf + 1
            args = [uf, uc, pf, pc]
            if host_decomp:
                args += decomp(plan, uf)
            rt[core.x][core.y] = args
        if smart and not live:
            continue
        kernels.append(
            ttnn.KernelDescriptor(
                defines=gd._kernel_defines() + ([("HOST_DECOMP", "1")] if host_decomp else []),
                kernel_source=FUSED,
                core_ranges=_crs(live) if smart else fused_cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=list(common),
                config=_cfg(proc, noc),
            )
        )
    if mode == "n_eb":
        kernels.append(
            ttnn.KernelDescriptor(
                defines=[],
                kernel_source=EMPTY,
                core_ranges=fused_cores,
                compile_time_args=[],
                runtime_args=ttnn.RuntimeArgs(),
                common_runtime_args=list(common),
                config=_cfg(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            )
        )
    if other_ranges:
        sub = gd.PagePlan(
            **{**plan.__dict__, "core_ranges": tuple(other_ranges), "all_cores": _crs([r[0] for r in other_ranges])}
        )
        rest = gd._build_page_descriptor(sub, input_tensor, output_tensor)
        kernels.extend(list(rest.kernels))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])


smart = os.environ.get("SR_SPLIT") == "smart"


def piece(unit_first, unit_count, part, parts, proc):
    """(first, count) of a RISC's piece of a core's units. Default: contiguous halves, part 0 one larger.
    SR_SPLIT=smart: NCRISC takes the first ceil(count / 2) units, BRISC the rest (a 1-unit core: BRISC alone);
    each kernel is launched only on the cores where its piece is non-empty."""
    if parts == 1:
        return unit_first, unit_count
    if smart:
        nc = (unit_count + 1) // 2 if unit_count >= 2 else 0
        if proc == ttnn.DataMovementProcessor.RISCV_1:
            return unit_first, nc
        return unit_first + nc, unit_count - nc
    b, extra = divmod(unit_count, parts)
    return unit_first + part * b + min(part, extra), b + (1 if part < extra else 0)


def decomp(plan, unit):
    """[base, jterm, j_cur, i_digit..., j_digit...] of a unit, as the writer's first-unit decomposition."""
    out_dims = [d * r for d, r in plan.dims]
    strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    i, j = divmod(unit, plan.rep_total)
    j_cur = j
    n = len(plan.dims)
    idig, jdig = [0] * n, [0] * n
    base = jterm = 0
    for k in range(n - 1, -1, -1):
        d, r = plan.dims[k]
        i, idig[k] = divmod(i, d)
        j, jdig[k] = divmod(j, r)
        base += idig[k] * strides[k]
        jterm += jdig[k] * d * strides[k]
    return [base, jterm, j_cur] + idig + jdig


def install():
    gd._BUILDERS[gd.REGIME_PAGES] = build
    gd._DESCRIPTOR_CACHE.clear()
    print(
        f"SR_INSTALL mode={os.environ.get('SR_MODE', 'base')} noc={os.environ.get('SR_NOC')} "
        f"maxk={os.environ.get('SR_MAXK')} cores={gd.MAX_NUM_CORES}",
        flush=True,
    )


TINY = str(KDIR / "gen_repeat_page_tiny.cpp")


def out_page_of(plan, unit):
    """Out page id of unit u = i * R_tot + j (row-major digits over the merged dims), as the writer computes it."""
    out_dims = [d * r for d, r in plan.dims]
    strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
    i, j = divmod(unit, plan.rep_total)
    page = 0
    for k in range(len(plan.dims) - 1, -1, -1):
        d, r = plan.dims[k]
        i, ik = divmod(i, d)
        j, jk = divmod(j, r)
        page += ik * strides[k] + jk * d * strides[k]
    return page


def tiny_ok(plan):
    return (
        plan.rep_w // plan.write_reps == 1
        and plan.write_reps == 1
        and plan.x_row_pages == 1
        and plan.out_row_pages == 1
    )


def build_tiny(plan, input_tensor, output_tensor):
    """SR_MODE tiny_n / tiny_b / tiny_split / tiny_2k (lean read-only NCRISC + lean write-only BRISC)."""
    mode = os.environ["SR_MODE"]
    assert tiny_ok(plan), "tiny kernel: no widening / segments"
    maxk = int(os.environ.get("SR_TINY_MAXK", "16"))
    assert max(r[2] for r in plan.core_ranges) <= maxk, "tiny kernel: too many units on a core"
    max_pages = max(r[4] for r in plan.core_ranges)
    parts = 2 if mode == "tiny_split" else 1
    region = gd._round_up(max_pages * plan.slot_bytes, 64)
    cb = ttnn.CBDescriptor(
        total_size=parts * region,
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=gd.CB_PAGES, data_format=output_tensor.dtype, page_size=plan.slot_bytes
            )
        ],
    )
    acc = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    acc += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    dev_pages = os.environ.get("SR_DEV_PAGES") == "1"
    common = [input_tensor.buffer_address(), output_tensor.buffer_address()]
    if dev_pages:
        out_dims = [d * r for d, r in plan.dims]
        strides = [gd._prod(out_dims[k + 1 :]) for k in range(len(out_dims))]
        common += [plan.rep_total]
        for (d, r), stride in zip(plan.dims, strides):
            common += [d, r, stride, d * stride]
    R1, R0 = ttnn.DataMovementProcessor.RISCV_1, ttnn.DataMovementProcessor.RISCV_0
    N1, N0 = ttnn.NOC.NOC_1, ttnn.NOC.NOC_0
    if mode == "tiny_n":
        specs = [(R1, N1, 0)]
    elif mode == "tiny_b":
        specs = [(R0, N0, 0)]
    elif mode == "tiny_split":
        specs = [(R0, N0, 0), (R1, N1, 0)]
        if os.environ.get("SR_SPLIT_FIRST") == "n":
            specs.reverse()
    else:  # tiny_2k
        specs = [(R1, N1, 1), (R0, N0, 2)]
    if len(specs) == 1 and os.environ.get("SR_NOC") is not None:
        specs = [(specs[0][0], N1 if os.environ["SR_NOC"] == "1" else N0, 0)]
    kernels = []
    for part, (proc, noc, kmode) in enumerate(specs):
        ct = [
            gd.CB_PAGES,
            plan.x_page_size,
            plan.x_page_bytes,
            plan.out_page_size,
            plan.out_page_bytes,
            plan.slot_bytes,
            kmode,
            (part if parts == 2 else 0) * region,
        ] + acc
        rt = ttnn.RuntimeArgs()
        live = []
        for core, unit_first, unit_count, _pf, _pc in plan.core_ranges:
            uf, uc = piece(unit_first, unit_count, part, parts, proc)
            if uc == 0:
                rt[core.x][core.y] = [0, 0, 0]
                continue
            live.append(core)
            pf = uf // plan.rep_total
            pc = (uf + uc - 1) // plan.rep_total - pf + 1
            args = [pf, pc, uc]
            if dev_pages:
                args.append(uf)
            else:
                for u in range(uf, uf + uc):
                    args += [u // plan.rep_total - pf, out_page_of(plan, u)]
            rt[core.x][core.y] = args
        if smart and not live:
            continue
        kernels.append(
            ttnn.KernelDescriptor(
                defines=[("TINY_DEVICE_PAGES", str(len(plan.dims)))] if dev_pages else [],
                kernel_source=TINY,
                core_ranges=_crs(live) if smart else plan.all_cores,
                compile_time_args=ct,
                runtime_args=rt,
                common_runtime_args=list(common),
                config=_cfg(proc, noc),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[cb])


_build_generic = build


def build(plan, input_tensor, output_tensor):  # noqa: F811
    if os.environ.get("SR_MODE", "base").startswith("tiny"):
        return build_tiny(plan, input_tensor, output_tensor)
    return _build_generic(plan, input_tensor, output_tensor)


_build_tiny_dispatch = build


def build(plan, input_tensor, output_tensor):  # noqa: F811
    """SR_MODE lean_w: the op's reader (NCRISC) + the tiny write-only kernel on BRISC (variant e)."""
    if os.environ.get("SR_MODE") != "lean_w":
        return _build_tiny_dispatch(plan, input_tensor, output_tensor)
    assert tiny_ok(plan) and all(r[4] <= plan.block_pages for r in plan.core_ranges)
    base = gd._build_page_descriptor(plan, input_tensor, output_tensor)
    acc = list(ttnn.TensorAccessorArgs(input_tensor).get_compile_time_args())
    acc += list(ttnn.TensorAccessorArgs(output_tensor).get_compile_time_args())
    ct = [
        gd.CB_PAGES,
        plan.x_page_size,
        plan.x_page_bytes,
        plan.out_page_size,
        plan.out_page_bytes,
        plan.slot_bytes,
        2,
        0,
    ] + acc
    rt = ttnn.RuntimeArgs()
    for core, uf, uc, pf, pc in plan.core_ranges:
        args = [pf, pc, uc]
        for u in range(uf, uf + uc):
            args += [u // plan.rep_total - pf, out_page_of(plan, u)]
        rt[core.x][core.y] = args
    writer = ttnn.KernelDescriptor(
        defines=[],
        kernel_source=TINY,
        core_ranges=_crs(live) if smart else plan.all_cores,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[input_tensor.buffer_address(), output_tensor.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    return ttnn.ProgramDescriptor(kernels=[base.kernels[0], writer], semaphores=[], cbs=list(base.cbs))


_build_lean_dispatch = build


def build(plan, input_tensor, output_tensor):  # noqa: F811
    """SR_MODE base_swap: the op's reader + writer with the NoCs swapped (reader NoC0, writer NoC1)."""
    if os.environ.get("SR_MODE") != "base_swap":
        return _build_lean_dispatch(plan, input_tensor, output_tensor)
    d = gd._build_page_descriptor(plan, input_tensor, output_tensor)
    r, w = d.kernels[0], d.kernels[1]
    r.config = _cfg(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0)
    w.config = _cfg(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1)
    return ttnn.ProgramDescriptor(kernels=[r, w], semaphores=[], cbs=list(d.cbs))

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""single_risc_fused experiment: a drop-in get_program_descriptor for g6_copy.

The plan (_plan) is the op's own; only the one_block program changes. The streamed plan keeps the
op's reader/writer CB pipeline (_build of the op module, unchanged).

Env (read once per process):
  G6SR_VARIANT  base | fused | split2 | unified (recommended; G6SR_CHUNKS=2)
  G6SR_RISC     fused: 0 (BRISC, RISCV_0) | 1 (NCRISC, RISCV_1)          default 0
  G6SR_NOC      fused: 0 | 1                                             default 0
  G6SR_IDLE     fused: 1 adds an empty kernel on the other RISC          default 0
  G6SR_CHUNKS   fused: N>1 splits a 1-page assignment into N trid chunks default 1
  G6SR_FLUSH_ONLY fused: 1 ends with writes_flushed (measurement only)   default 0
  G6SR_SPLIT_NOCS split2: "<noc of RISCV_0><noc of RISCV_1>"            default "10"
"""

import os
from pathlib import Path

import ttnn
import ttnn.operations.g6_copy.g6_copy_program_descriptor as PD

KDIR = Path(__file__).parent / "kernels"
VARIANT = os.environ.get("G6SR_VARIANT", "base")
RISC = int(os.environ.get("G6SR_RISC", "0"))
NOC = int(os.environ.get("G6SR_NOC", "0"))
IDLE = os.environ.get("G6SR_IDLE", "0") == "1"
CHUNKS = int(os.environ.get("G6SR_CHUNKS", "1"))
FLUSH_ONLY = os.environ.get("G6SR_FLUSH_ONLY", "0") == "1"
SPLIT_NOCS = os.environ.get("G6SR_SPLIT_NOCS", "10")
PAGE_TRIDS = os.environ.get("G6SR_PAGE_TRIDS", "0") == "1"
# "<rd><wr>", e.g. "01": dynamic NoC mode, reads on NoC0 and writes on NoC1 from the one RISC. "" = dedicated.
RDWR_NOCS = os.environ.get("G6SR_RDWR_NOCS", "")
XNOC = os.environ.get("G6SR_XNOC", "0") == "1"

# Measurement only: drop the op's 16 KiB block cap so a big shape takes the one_block plan (the
# split2 path then runs it as two end-to-end halves per core). Not part of the recommended diff.
if os.environ.get("G6SR_FORCE_ONE_BLOCK", "0") == "1":
    PD.BLOCK_BYTES = None

_PROC = {0: ttnn.DataMovementProcessor.RISCV_0, 1: ttnn.DataMovementProcessor.RISCV_1}
_NOCS = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}


def _cfg(risc, noc, dynamic=False):
    mode = ttnn.NOC_MODE.DM_DYNAMIC_NOC if dynamic else ttnn.NOC_MODE.DM_DEDICATED_NOC
    return ttnn.DataMovementConfigDescriptor(processor=_PROC[risc], noc=_NOCS[noc], noc_mode=mode)


def _fused_kernel(inp, out, plan, risc, noc, ranges, defines):
    """ranges: core -> (first_page, num_pages, rotation, l1_offset)."""
    src_ct = ttnn.TensorAccessorArgs(inp)
    dst_ct = ttnn.TensorAccessorArgs(out)
    assert not src_ct.get_common_runtime_args() and not dst_ct.get_common_runtime_args()
    rt = ttnn.RuntimeArgs()
    for w in plan.work:
        rt[w.core.x][w.core.y] = list(ranges[(w.core.x, w.core.y)])
    return ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "g6_copy_fused.cpp"),
        core_ranges=plan.all_cores,
        compile_time_args=[PD.CB_PAGE_STAGING, *src_ct.get_compile_time_args(), *dst_ct.get_compile_time_args()],
        runtime_args=rt,
        common_runtime_args=[inp.buffer_address(), out.buffer_address()],
        defines=defines,
        config=_cfg(risc, noc, any(k == "G6SR_WR_NOC" for k, _ in defines)),
    )


def _cb(inp, plan):
    return ttnn.CBDescriptor(
        total_size=plan.cb_pages * plan.page_bytes,
        core_ranges=plan.all_cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=PD.CB_PAGE_STAGING, data_format=inp.dtype, page_size=plan.page_bytes)
        ],
    )


def _build_fused(inp, out, plan):
    defines = []
    chunks = CHUNKS
    if chunks > 1 and plan.page_bytes < 64 * chunks:
        chunks = 1  # not expressible on this page size: plain fused
    if chunks > 1:
        defines.append(("G6SR_CHUNKS", str(chunks)))
    if FLUSH_ONLY:
        defines.append(("G6SR_FLUSH_ONLY", "1"))
    if PAGE_TRIDS:
        defines.append(("G6SR_PAGE_TRIDS", "1"))
    if XNOC:
        assert not IDLE
        defines.append(("G6SR_XNOC", "1"))
    if RDWR_NOCS:
        defines += [("G6SR_RD_NOC", RDWR_NOCS[0]), ("G6SR_WR_NOC", RDWR_NOCS[1])]
    ranges = {(w.core.x, w.core.y): (w.first_page, w.num_pages, w.walk_rotation, 0) for w in plan.work}
    kernels = [_fused_kernel(inp, out, plan, RISC, NOC, ranges, defines)]
    if IDLE:
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KDIR / "g6_copy_idle.cpp"),
                core_ranges=plan.all_cores,
                compile_time_args=[],
                runtime_args=ttnn.RuntimeArgs(),
                common_runtime_args=[],
                defines=[],
                config=_cfg(1 - RISC, 1 - NOC),
            )
        )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[_cb(inp, plan)])


def _build_split2(inp, out, plan):
    # RISCV_0 copies the first ceil(n/2) pages, RISCV_1 the rest, each read -> barrier -> write itself.
    r0, r1 = {}, {}
    for w in plan.work:
        a = (w.num_pages + 1) // 2
        b = w.num_pages - a
        r0[(w.core.x, w.core.y)] = (w.first_page, a, w.walk_rotation, 0)
        r1[(w.core.x, w.core.y)] = (w.first_page + a, b, w.walk_rotation, a * plan.page_bytes)
    n0, n1 = int(SPLIT_NOCS[0]), int(SPLIT_NOCS[1])
    defines = []
    if CHUNKS > 1 and plan.page_bytes >= 64 * CHUNKS:
        defines.append(("G6SR_CHUNKS", str(CHUNKS)))
    if PAGE_TRIDS:
        defines.append(("G6SR_PAGE_TRIDS", "1"))
    kernels = [
        _fused_kernel(inp, out, plan, 0, n0, r0, defines),
        _fused_kernel(inp, out, plan, 1, n1, r1, defines),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[_cb(inp, plan)])


def _core_set(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _build_unified(inp, out, plan):
    """The recommended one_block program.
    1-page cores: one kernel on BRISC, reads on NoC0 (2 trid chunks), writes on NoC1 (borrowed, XNOC);
                  NCRISC has no kernel there.
    >=2-page cores: split2 (BRISC/NoC1 copies the first ceil(n/2) pages, NCRISC/NoC0 the rest), each
                  RISC read -> barrier -> write -> barrier on its own NoC, no CB handshake."""
    one = [w for w in plan.work if w.num_pages == 1]
    many = [w for w in plan.work if w.num_pages >= 2]
    kernels = []
    if one:
        defines = [("G6SR_XNOC", "1")]
        if CHUNKS > 1 and plan.page_bytes >= 64 * CHUNKS:
            defines.append(("G6SR_CHUNKS", str(CHUNKS)))
        sub = plan.__class__(**{**plan.__dict__, "work": tuple(one), "all_cores": _core_set([w.core for w in one])})
        ranges = {(w.core.x, w.core.y): (w.first_page, 1, w.walk_rotation, 0) for w in one}
        kernels.append(_fused_kernel(inp, out, sub, 0, 0, ranges, defines))
    if many:
        sub = plan.__class__(**{**plan.__dict__, "work": tuple(many), "all_cores": _core_set([w.core for w in many])})
        r0, r1 = {}, {}
        for w in many:
            a = (w.num_pages + 1) // 2
            r0[(w.core.x, w.core.y)] = (w.first_page, a, w.walk_rotation, 0)
            r1[(w.core.x, w.core.y)] = (w.first_page + a, w.num_pages - a, w.walk_rotation, a * plan.page_bytes)
        kernels.append(_fused_kernel(inp, out, sub, 0, 1, r0, []))
        kernels.append(_fused_kernel(inp, out, sub, 1, 0, r1, []))
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[_cb(inp, plan)])


_CACHE = {}


def get_program_descriptor(inp, out):
    if VARIANT == "base":
        return PD.get_program_descriptor(inp, out)
    device = inp.device()
    grid = device.compute_with_storage_grid_size()
    key = (tuple(inp.shape), inp.dtype, inp.layout, inp.buffer_num_pages(), inp.buffer_aligned_page_size())
    d = _CACHE.get(key)
    if d is None:
        plan = PD._plan(grid, inp.buffer_num_pages(), inp.buffer_aligned_page_size(), PD._num_dram_banks(device))
        if plan.plan != "one_block":
            d = PD._build(inp, out, plan)
        elif VARIANT == "fused":
            d = _build_fused(inp, out, plan)
        elif VARIANT == "unified":
            d = _build_unified(inp, out, plan)
        elif VARIANT == "split2":
            d = _build_split2(inp, out, plan)
        else:
            raise ValueError(VARIANT)
        _CACHE[key] = (d, plan.plan == "one_block")
        return d
    d, fused = d
    if fused:
        for k in d.kernels:
            if len(k.common_runtime_args) == 2:
                k.common_runtime_args[0] = inp.buffer_address()
                k.common_runtime_args[1] = out.buffer_address()
    else:
        d.kernels[0].common_runtime_args[0] = inp.buffer_address()
        d.kernels[1].common_runtime_args[0] = out.buffer_address()
    return d

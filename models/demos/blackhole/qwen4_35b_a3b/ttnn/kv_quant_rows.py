# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host wrapper of W2 ``kv_quant_rows`` (P2 M3): the PREFILL row writer of the raw fp8_e4m3 KV pool.  b5-model ``p2/P2_M3_R1_DESIGN_v3.md`` s2b, s3, s4; kernel ``ttnn/fused/qsa_q4/kernels/kv_quant_rows.cpp``; plan model
``ttnn/kv_quant_rows_plan.py`` (work split, guards, the op order the kernel implements).

``kv_quant_rows(source, ids, pool, t_real=, lane=)`` quantizes the ``tp`` bf16 source rows ``[1, 1, tp, 512]`` (row = ``[V 256 | K 256]``, ROW_MAJOR, DRAM) with THE quantizer (``kv_quant.h`` ``write_row_rm``: bit-equal to the
decode writer W1) and writes row ``i`` to the pool row ``ids[i]``.  ``ids`` is the per-device uint32 ROW_MAJOR tensor ``[1, 1, ceil(tp / 256), 256]`` of ``kv_ids.write_ids`` (the tail of the last page a VALID id); the pool is
``[1, 1, rows, C]`` FP8_E4M3 ROW_MAJOR with C = 512 (plain) or 576 (K-split: ``[V | ones 0x38 | K | pad 0]``).  The program is ONE per ``(core set, C, flag build)``, and the core set depends on ``tp`` (the default is ``plan.cores_for(tp)``:
at least 32 rows per core, at most the compute grid); tensor addresses, ``t_real`` and ``lane`` are runtime args and are not
hashed, so a different chunk of the same width re-uses the compiled program.  ``flag`` (optional, ``kv_pool.nan_flag_create``): the diagnostic NaN flag build (design v3 s4: only OWNER cores write, ``lane`` is the pair-local lane of the owner
pair and one mesh-wide runtime arg).  The shipping build has no flag.  Returns ``pool``.
"""

from __future__ import annotations

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_rows_plan as plan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp

KERNEL = fp.kernel_source("qsa_q4", "kv_quant_rows.cpp")
KERNEL_OPT = (
    "O2"  # the instruction budget of kv_quant.h is measured at -O2 (tests/test_kv_quant_budget_no_device.py), as for W1
)
FAULTS = (
    "KQ_FAULT_FLIP",
    "KQ_FAULT_NO_STAGE_WBAR",
)  # canary builds of the silicon fault arm F' (design v3 s7); never in production


def check_tensors(source, ids, pool, flag=None) -> tuple[int, int]:
    """The layout / dtype contract of the four tensors; returns ``(tp, row_bytes)``.  Raises ValueError."""
    if len(source.shape) != 4 or tuple(source.shape)[:2] != (1, 1) or source.shape[3] != plan.SRC_COLS:
        raise ValueError(f"source {tuple(source.shape)}: want [1, 1, tp, {plan.SRC_COLS}]")
    tp = int(source.shape[2])
    if source.dtype != ttnn.bfloat16 or source.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"source must be bfloat16 ROW_MAJOR, got {source.dtype} {source.layout}")
    plan.check_ids_shape(tuple(ids.shape), tp)
    if ids.dtype != ttnn.uint32 or ids.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"ids must be uint32 ROW_MAJOR, got {ids.dtype} {ids.layout}")
    if len(pool.shape) != 4 or tuple(pool.shape)[:2] != (1, 1):
        raise ValueError(f"pool {tuple(pool.shape)}: want the flat pool [1, 1, rows, C]")
    if pool.dtype != ttnn.DataType.FP8_E4M3 or pool.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"pool must be FP8_E4M3 ROW_MAJOR, got {pool.dtype} {pool.layout}")
    c = plan.check_pool_row_bytes(int(pool.shape[3]))
    if flag is not None and (
        tuple(flag.shape) != (1, 1, plan.N_LANES, plan.FLAG_PAGE_BYTES // 4) or flag.dtype != ttnn.uint32
    ):
        raise ValueError(f"flag {tuple(flag.shape)} {flag.dtype}: want uint32 [1, 1, {plan.N_LANES}, 16]")
    return tp, c


def kv_quant_rows(source, ids, pool, *, t_real: int, lane: int = 0, flag=None, cores: int | None = None, faults=()):
    """See the module docstring.  ``cores`` defaults to ``plan.cores_for(tp)`` (>= 32 rows per core, at most the compute grid)."""
    tp, c = check_tensors(source, ids, pool, flag)
    plan.check_args(tp, t_real, lane)
    for f in faults:
        if f not in FAULTS:
            raise ValueError(f"unknown fault build {f!r}: {FAULTS}")
    mesh = source.device()
    grid = mesh.compute_with_storage_grid_size()
    n = plan.cores_for(tp) if cores is None else int(cores)
    if not 1 <= n <= grid.x * grid.y:
        raise ValueError(f"cores {n}: want 1 .. {grid.x * grid.y}")
    coords = [ttnn.CoreCoord(i // grid.y, i % grid.y) for i in range(n)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(cc, cc) for cc in coords])
    n_id_pages = int(ids.shape[2])
    addrs = [
        source.buffer_address(),
        ids.buffer_address(),
        pool.buffer_address(),
        flag.buffer_address() if flag is not None else 0,
    ]
    runtime = [
        (cc, [*addrs, lo, hi, n_id_pages, t_real, lane]) for cc, (lo, hi) in zip(coords, plan.core_ranges(tp, n))
    ]
    compile_args = [*fp.accessor_args(source), *fp.accessor_args(ids), *fp.accessor_args(pool)]
    if flag is not None:
        compile_args += fp.accessor_args(flag)
    defines = [("KQ_KS", "1" if c == 576 else "0"), ("KQ_NAN_FLAG", "1" if flag is not None else "0")]
    defines += [(f, "1") for f in faults]
    kernel = fp.reader_kernel(KERNEL, core_set, compile_args, runtime, defines=defines, opt_level=KERNEL_OPT)
    cb = fp.cb_descriptor(0, ttnn.uint32, plan.ALIGN, plan.scratch_pages(c), core_set)
    io = [source, ids] + ([flag] if flag is not None else []) + [pool]
    fp.run_program(io, fp.program_descriptor([kernel], cbs=[cb]))
    return pool

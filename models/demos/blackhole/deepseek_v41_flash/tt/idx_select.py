# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_IDX_SELASC=1 (call time, default off; NOT bit-exact): the indexer's top-k entry ids in ascending order from the masked score
rows in ONE program (idx_sel_kernels/sel_asc.cpp), instead of topk_large_indices + the ascending id sort (two programs).

The selected set is the same except among the entries tied with the k-th bf16 score: this kernel takes them lowest index first,
topk_large_indices keeps a set that follows no index rule (sim/run/tie1 of dense2). Exact radix select on the bf16 order key: a 256-bin
histogram of the high byte, then of the low byte inside the boundary bin; each row is split over P cores, core 0 of the row reduces the
histograms and gathers the ids. Rows with fewer than k valid entries (entries at the mask value are not valid) end in 0xFFFFFFFF.
"""
import os

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.idx_score import NEG_BITS
from models.demos.blackhole.deepseek_v41_flash.tt.mhc_collapse import _acc, _cb, _hash

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "idx_sel_kernels")


def enabled():
    return os.environ.get("DSV41_IDX_SELASC", "0") == "1"


def _scratch(k, M, P):
    o_h = (M * 2 + 63) // 64 * 64
    o_row = o_h + 1024 + 1040 + k * 4 + M * 4 + 64 + k * 4 + 16 + P * 1024 + P * 1040
    return (o_row + k * 4 + 63) // 64 * 64 + 256


def plan(R, ns, ncores, P=None):
    """-> (P cores per row, M entries per core)"""
    P = P or int(os.environ.get("DSV41_IDX_SELASC_P", "0")) or max(1, min(8, ncores // R))
    M = -(-ns // P)
    M = -(-M // 32) * 32
    return -(-ns // M), M


def sel_asc(sc, k, valid=None, P=None):
    """sc bf16 ROW_MAJOR, last dim ns, R rows (masked entries at NEG_BITS) -> ids uint32 ROW_MAJOR [R,1,1,k], ascending, 0xFFFFFFFF after
    the valid entries of a row. ``valid``: device tensor whose first u32 is the live length of the rows (as for topk_large_indices'
    valid_length_tensor: the score kernel writes only that prefix); None = all ns entries."""
    md = sc.device()
    ns = int(sc.shape[-1])
    R = sc.volume() // ns
    assert sc.dtype == ttnn.bfloat16 and sc.layout == ttnn.ROW_MAJOR_LAYOUT and ns % 32 == 0 and ns < (1 << 24), (
        sc.dtype,
        ns,
    )
    grid = md.compute_with_storage_grid_size()
    P, M = plan(R, ns, grid.x * grid.y, P)
    assert R * P <= grid.x * grid.y, (R, P)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([R, 1, 1, k]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
    )
    cores = [(j % grid.x, j // grid.x) for j in range(R * P)]
    phys = [md.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for x, y in cores]
    rt = ttnn.RuntimeArgs()
    for r in range(R):
        lead = phys[r * P]
        allp = []
        for c in range(P):
            allp += [phys[r * P + c].x, phys[r * P + c].y]
        for p in range(P):
            x, y = cores[r * P + p]
            rt[x][y] = [r, p, lead.x, lead.y] + (allp if p == 0 else [])
    cs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    ct = (
        [k, ns, M, P, NEG_BITS, 0]
        + _acc(sc)
        + _acc(out)
        + [int(valid is not None)]
        + _acc(valid if valid is not None else sc)
    )
    kern = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "sel_asc.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cs,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=[
            sc.buffer_address(),
            out.buffer_address(),
            valid.buffer_address() if valid is not None else 0,
        ],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(
        kernels=[kern],
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cs, initial_value=0) for i in range(5)],
        cbs=[_cb(cs, 0, 1, _scratch(k, M, P), ttnn.uint32)],
    )
    prog.custom_program_hash = _hash(0x5E1, R, ns, k, P, M, tuple(ct))
    ttnn.generic_op([sc, out] + ([valid] if valid is not None else []), prog)
    return out

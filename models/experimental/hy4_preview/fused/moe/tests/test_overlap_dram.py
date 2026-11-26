# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What a second set of DRAM readers on the chip costs the expert stream (goal50/overlap NOTES, E2): the expert
program of tests/test_overlap_rate.py on 16 + 32 reader cores as sub-device 0 (columns 0..3, 7..9) and, on 20 cores
of sub-device 1 (columns 4..6, 10..11), fused/model/kernels/dram_load.cpp reading the same banks. One chip, no fabric.

    HY4_MOCK=1 pytest <this file>                      (both programs prepared; the mock cannot load a manager)
    HY4_MOE_BOARD=1 TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x

Per load (MB the 20 cores read together: HY4_OVD_LOADS, default 3.6, 9.6, 40): a trace of the load alone, of
[load, experts] (both sub-devices at once) and, once, of the experts alone; us per replay, the expert cores' ends
after the hub's release, the load cores' own durations. The union is HY4_OVD_UNION slots (16). Lines: HY4_OVD.
"""

import os
import statistics
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_common import transport as tp
from models.experimental.hy4_preview.fused.moe import layout as L
from models.experimental.hy4_preview.fused.moe.program import MOCK, RoutedExperts
from models.experimental.hy4_preview.fused.moe.tests.test_rate import CYCLE_NS, TRACE_REGION, _streams

KERNEL = str(Path(__file__).parent.parent.parent / "model" / "kernels" / "dram_load.cpp")
LOADS = [float(v) for v in os.environ.get("HY4_OVD_LOADS", "3.6,9.6,40").split(",")]
UNION = int(os.environ.get("HY4_OVD_UNION", "16"))
HOLD_US = float(os.environ.get("HY4_OVD_HOLD_US", "12"))
EXPERTS = 32
CHUNK = 8192
SD0_COLS, SD1_COLS = (0, 1, 2, 3, 7, 8, 9), (4, 5, 6, 10, 11)
LOAD_CORES = [(x, y) for y in range(4) for x in SD1_COLS]  # 20 cores
REPLAYS = 20


def load_program(w_gu, scratch, words, megabytes):
    per_core = int(megabytes * 1e6 / len(LOAD_CORES)) // CHUNK * CHUNK
    span = (w_gu.volume() // 2 // L.BANKS) // CHUNK * CHUNK  # (BFP4: at least half a byte a value, a shard a bank)
    span = min(span, 4 << 20)
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(LOAD_CORES):
        rt[x][y] = [
            int(HOLD_US * 1350),
            i % L.BANKS,
            w_gu.buffer_address(),
            span,
            per_core,
            CHUNK,
            scratch.buffer_address(),
            words.buffer_address(),
        ]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=tp.core_set(LOAD_CORES),
        compile_time_args=[],
        runtime_args=rt,
        defines=[],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[]), per_core * len(LOAD_CORES)


def timed(device, launches):
    """us per replay of the trace of `launches` (callables) in that order."""
    for fn in launches:
        fn()
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    for fn in launches:
        fn()
    ttnn.end_trace_capture(device, trace, cq_id=0)
    ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
    ttnn.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(REPLAYS):
        ttnn.execute_trace(device, trace, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    us = (time.perf_counter() - t0) * 1e6 / REPLAYS
    ttnn.release_trace(device, trace)
    return us


@pytest.mark.parametrize("device_params", [{"trace_region_size": TRACE_REGION}], indirect=True)
def test_overlap_dram(device):
    # 2026-11-26 22:18 UTC (log g50w_ovd_first): the first board run TIMED OUT at the first launch of the load program
    # alone; its 20 cores' BRISCs were left inside IRQ 3 and the board had to be reset (goal50/overlap NOTES, section
    # 7). Not to be run on the board until the cause is known and the lead has answered.
    if not MOCK and os.environ.get("HY4_OVD_ALLOW") != "1":
        pytest.skip("test_overlap_dram hung 20 cores on its first board run (goal50/overlap NOTES section 7)")
    grid = device.compute_with_storage_grid_size()
    share = L.tp_share(8)
    op = RoutedExperts(
        device, share, defines=[("HY4_TIMING", "1")], mode="rect", fidelity="p02", gate_up_per_bank=2, down_per_bank=4
    )
    kernel_cores = {(c.x, c.y) for c in list(op.g_kernel_cores) + list(op.d_kernel_cores) + list(op.fin)} | {
        (op.hub.x, op.hub.y)
    }
    assert all(x in SD0_COLS for x, _ in kernel_cores), sorted(kernel_cores)
    w_gu, w_dn = _streams(device, share, EXPERTS if not MOCK else 2)
    scratch = tp.core_buffer(device, LOAD_CORES, CHUNK, ttnn.uint32, width=16)
    words = tp.core_buffer(device, LOAD_CORES, 64, ttnn.uint32, width=16)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(L.ROWS, L.HIDDEN, generator=g)
    U = UNION if not MOCK else 2
    op.set_inputs(x, torch.randperm(EXPERTS if not MOCK else 2, generator=g)[:U].tolist(), torch.full((L.ROWS, U), 2.827 / 8))
    label = f"experts beside a DRAM load [16 + 32 reader cores, union {U}, {len(LOAD_CORES)} load cores]"
    run = ttnn.experimental.prepare_generic_op if MOCK else ttnn.generic_op
    if MOCK:
        op(w_gu, w_dn)
        desc, _ = load_program(w_gu, scratch, words, 3.6)
        run([words, words], desc)
        logger.info(f"HY4_OVD {label}: both programs prepared on the mock (no manager: the mock cannot load one)")
        return
    cols = lambda xs: ttnn.CoreRangeSet(
        {ttnn.CoreRange(ttnn.CoreCoord(x, 0), ttnn.CoreCoord(x, grid.y - 1)) for x in xs}
    )
    manager = device.create_sub_device_manager([ttnn.SubDevice([cols(SD0_COLS)]), ttnn.SubDevice([cols(SD1_COLS)])], 0)
    device.load_sub_device_manager(manager)
    try:
        device.set_sub_device_stall_group([ttnn.SubDeviceId(0), ttnn.SubDeviceId(1)])
        us = lambda cycles: cycles * CYCLE_NS / 1e3

        def experts():
            op(w_gu, w_dn)

        def ends():
            _, status = op.read_output()
            assert status[1:6] == [0, 0, 0, 0, 0], f"a core timed out: {[hex(v) for v in status[:6]]}"
            t = op.read_timing()
            g_end = [c[3] for cores in t["gate_up"].values() for c in cores]
            d_end = [c[3] for cores in t["down"].values() for c in cores]
            return us(statistics.median(g_end)), us(max(g_end)), us(statistics.median(d_end)), us(max(d_end))

        alone = timed(device, [experts])
        e0 = ends()
        logger.info(
            f"HY4_OVD {label} the experts alone (manager loaded): {alone:.1f} us a replay; gate|up end median "
            f"{e0[0]:.1f} max {e0[1]:.1f}, down end median {e0[2]:.1f} max {e0[3]:.1f} us after the release"
        )
        for mb in LOADS:
            desc, nbytes = load_program(w_gu, scratch, words, mb)
            load = lambda: ttnn.generic_op([words, words], desc)
            l_alone = timed(device, [load])
            rows = (ttnn.to_torch(words).to(torch.int64) & 0xFFFFFFFF).reshape(-1, 16)
            d_alone = sorted(us((int(r[1]) - int(r[0])) & 0xFFFFFFFF) for r in rows)
            both = timed(device, [load, experts])
            e = ends()
            rows = (ttnn.to_torch(words).to(torch.int64) & 0xFFFFFFFF).reshape(-1, 16)
            d_both = sorted(us((int(r[1]) - int(r[0])) & 0xFFFFFFFF) for r in rows)
            logger.info(
                f"HY4_OVD {label} load {nbytes / 1e6:.1f} MB (held {HOLD_US:.0f} us after its launch): alone "
                f"{l_alone:.1f} us a replay, its cores' reads median {statistics.median(d_alone):.1f} max "
                f"{d_alone[-1]:.1f} us ({nbytes / (d_alone[-1] * 1e-6) / 1e9:.0f} GB/s); [load, experts] {both:.1f} "
                f"us a replay; experts: gate|up end median {e[0]:.1f} max {e[1]:.1f}, down end median {e[2]:.1f} max "
                f"{e[3]:.1f} us after the release ({e[3] - e0[3]:+.1f} against alone); the load's reads median "
                f"{statistics.median(d_both):.1f} max {d_both[-1]:.1f} us"
            )
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)

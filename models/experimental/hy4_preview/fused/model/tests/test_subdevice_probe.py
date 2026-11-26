# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Do two generic_op programs on disjoint cores of ONE chip run at the same time when the chip's grid is split into
two sub-devices (goal50/overlap NOTES 1.2)? Measurement only, one chip, no fabric, no circular buffer, no DRAM.

    HY4_MOCK=1 pytest <this file>
    TT_METAL_OPERATION_TIMEOUT_SECONDS=15 pytest <this file> -x

The program: kernels/hold.cpp on one core (it holds the core for HOLD_US of its own wall clock and returns; it
leaves its start and end stamps in 3 words of its L1). A on core (2, 2), A2 on (3, 3), B on (8, 6).
  without a sub-device manager      traces [A], [A, B]: the second is expected to take two holds (one program at a
                                    time on a chip: cq_dispatch.cpp process_go_signal_mcast_cmd)
  with the manager loaded           sub-device 0 = columns 0..5, sub-device 1 = columns 6..11:
                                    [A, B] (two sub-devices), [A, A2] (one), [A, B, A2, B]
Per trace: us per replay (20 replays behind one synchronize) and, from the last replay, the stamps of A and B on
the chip's clock: do the two holds overlap. Lines start with HY4_SD.
"""

import os
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_common import transport as tp

MOCK = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))
KERNEL = str(Path(__file__).parent.parent / "kernels" / "hold.cpp")
HOLD_US = int(os.environ.get("HY4_SD_HOLD_US", "200"))
CYCLES_PER_US = 1350
A, A2, B = (2, 2), (3, 3), (8, 6)
REPLAYS = 20


def program(core, words):
    rt = ttnn.RuntimeArgs()
    rt[core[0]][core[1]] = [HOLD_US * CYCLES_PER_US, words]
    kernel = ttnn.KernelDescriptor(
        kernel_source=KERNEL,
        core_ranges=tp.core_set([core]),
        compile_time_args=[],
        runtime_args=rt,
        defines=[],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])


def launch(device, buffer, cores):
    for core in cores:
        desc = program(core, buffer.buffer_address())
        (ttnn.experimental.prepare_generic_op if MOCK else ttnn.generic_op)([buffer, buffer], desc)


def timed(device, buffer, cores):
    """us per replay of the trace of `cores`' programs in that order."""
    launch(device, buffer, cores)
    ttnn.synchronize_device(device)
    trace = ttnn.begin_trace_capture(device, cq_id=0)
    launch(device, buffer, cores)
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


def stamps(buffer, cores):
    """{core: (start, end, runs)} of the cores' words (the buffer's shards are in the core set's order)."""
    rows = (ttnn.to_torch(buffer).to(int) & 0xFFFFFFFF).reshape(-1, 16)
    order = sorted(set(cores), key=lambda c: (c[1], c[0]))  # row-major shards
    return {c: tuple(int(v) for v in rows[order.index(c)][:3]) for c in cores}


@pytest.mark.parametrize("device_params", [{"trace_region_size": 1 << 20}], indirect=True)
def test_subdevice_probe(device):
    grid = device.compute_with_storage_grid_size()
    assert (grid.x, grid.y) == (12, 10), (grid.x, grid.y)
    buffer = tp.core_buffer(device, [A, A2, B], 64, ttnn.uint32, width=16)
    label = f"sub-device probe [hold {HOLD_US} us]"
    if MOCK:
        # (the mock has no command queue: load_sub_device_manager segfaults on it (log g50w_sd_mock). The closest
        # that works: the three programs prepared without a manager)
        launch(device, buffer, [A, A2, B])
        logger.info(f"HY4_SD {label}: the three programs prepared on the mock (no manager: the mock cannot load one)")
        return
    else:
        one, two = timed(device, buffer, [A]), timed(device, buffer, [A, B])
        s = stamps(buffer, [A, B])
        gap = ((s[B][0] - s[A][1]) & 0xFFFFFFFF) / CYCLES_PER_US
        logger.info(
            f"HY4_SD {label} without a manager: [A] {one:.1f} us a replay, [A, B] {two:.1f} us; B's start "
            f"{gap if gap < 1e6 else gap - (1 << 32) / CYCLES_PER_US:.1f} us after A's end"
        )
    left = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, grid.y - 1))})
    right = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(6, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    manager = device.create_sub_device_manager([ttnn.SubDevice([left]), ttnn.SubDevice([right])], 0)
    device.load_sub_device_manager(manager)
    try:
        device.set_sub_device_stall_group([ttnn.SubDeviceId(0), ttnn.SubDeviceId(1)])
        out = {}
        for name, cores in (("[A, B]", [A, B]), ("[A, A2]", [A, A2]), ("[A, B, A2, B]", [A, B, A2, B])):
            out[name] = timed(device, buffer, cores)
            if name == "[A, B]":
                s = stamps(buffer, [A, B])
                d = lambda a, b: (((b - a) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000
                lead = d(s[A][0], s[B][0]) / CYCLES_PER_US
                both = (min(s[A][1], s[B][1]) - max(s[A][0], s[B][0])) / CYCLES_PER_US
                logger.info(
                    f"HY4_SD {label} two sub-devices, the last replay of [A, B] on the chip's clock: B started "
                    f"{lead:.1f} us after A started; the two holds overlap for {both:.1f} us of {HOLD_US}"
                )
        logger.info(
            f"HY4_SD {label} with the manager loaded (sub-device 0 = columns 0..5, 1 = columns 6..11), us a replay: "
            + ", ".join(f"{k} {v:.1f}" for k, v in out.items())
        )
    finally:
        ttnn.synchronize_device(device)
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_loopback():
    import ttnn

    device = ttnn.open_device(device_id=0)
    try:
        sizes = (10 * 1024, 128 * 1024 - 32, 512 * 1024, 1024 * 1024)
        # Each tensor has a single page, so its address stays in bank 0.
        shape = (1, max(sizes) // 2)
        src, dst, scratch = [
            ttnn.empty(
                shape,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=memory_config,
            )
            for memory_config in (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
        ]
        core = ttnn.CoreCoord(0, 0)
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        for size in sizes:
            args = ttnn.RuntimeArgs()
            args[0][0] = [scratch.buffer_address(), src.buffer_address(), 0, dst.buffer_address(), 0, size]
            kernel = ttnn.KernelDescriptor(
                kernel_source="tt_metal/programming_examples/profiler/test_noc_event_profiler/kernels/loopback_dram_copy.cpp",
                core_ranges=cores,
                runtime_args=args,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            ttnn.generic_op([src, scratch, dst], ttnn.ProgramDescriptor(kernels=[kernel], cbs=[], semaphores=[]))
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
    finally:
        ttnn.close_device(device)


def test_noc_trace_transfer_size(tmp_path):
    from tt_py_test_utils_common.utility_functions import is_wormhole_b0, is_blackhole

    if not (is_wormhole_b0() or is_blackhole()) or os.getenv("TT_METAL_SLOW_DISPATCH_MODE"):
        pytest.skip("Requires Wormhole or Blackhole fast dispatch")

    env = dict(
        os.environ,
        TT_METAL_CACHE=str(tmp_path / "kernel_cache"),
        TT_METAL_DEVICE_PROFILER="1",
        TT_METAL_DEVICE_PROFILER_NOC_EVENTS="1",
        TT_METAL_DEVICE_PROFILER_NOC_EVENTS_RPT_PATH=str(tmp_path),
        TT_METAL_PROFILER_DIR=str(tmp_path),
    )
    subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, check=True, timeout=120)
    events = [event for trace in tmp_path.glob("noc_trace_dev*.json") for event in json.loads(trace.read_text())]
    transfer_sizes = {
        event_type: sorted(event["num_bytes"] for event in events if event.get("type") == event_type)
        for event_type in ("READ", "WRITE_")
    }
    print(f"Traced transfer sizes: {transfer_sizes}")
    expected = [10240, 131040, 524288, 1048544]
    assert transfer_sizes == {"READ": expected, "WRITE_": expected}

    with (tmp_path / ".logs" / "profile_log_device.csv").open() as log:
        next(log)  # Architecture header.
        packed_events = [
            int(row["data"])
            for row in csv.DictReader(log, skipinitialspace=True)
            if row["type"] == "TS_DATA" and (int(row["data"]) & 0xFF) in (1, 11)
        ]
    assert len(packed_events) == 8
    assert all(event & (1 << 42) for event in packed_events)


if __name__ == "__main__":
    _run_loopback()

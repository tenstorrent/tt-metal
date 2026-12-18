# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A kernel starts with every NOC transaction-ID outstanding count at zero."""

import pytest
import torch
import ttnn

KERNELS = "tests/ttnn/unit_tests/operations/debug/kernels/noc_trid_counts"
NUM_NOCS, NUM_IDS = 2, 16


def run_one_kernel(device, kernel, cores, cb_cores, runtime_args, compile_time_args, output, noc=0):
    """Runs one data movement kernel as its own program: on BRISC with NOC 0, or on NCRISC with NOC 1."""
    dummy = ttnn.from_torch(torch.zeros(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    cbs = [
        ttnn.CBDescriptor(
            total_size=2048,
            core_ranges=cb_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=2048)],
        )
    ]
    descriptor = ttnn.KernelDescriptor(
        kernel_source=f"{KERNELS}/{kernel}",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=compile_time_args,
        runtime_args=runtime_args,
        config=ttnn.DataMovementConfigDescriptor(
            processor=[ttnn.DataMovementProcessor.RISCV_0, ttnn.DataMovementProcessor.RISCV_1][noc],
            noc=[ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][noc],
        ),
    )
    return ttnn.generic_op([dummy, output], ttnn.ProgramDescriptor(kernels=[descriptor], cbs=cbs, semaphores=[]))


def test_multicast_leaves_trid_counts_zero_for_next_kernel(device):
    if not (ttnn.device.is_wormhole_b0(device) or ttnn.device.is_blackhole(device)):
        pytest.skip("only the Wormhole and Blackhole firmware clears the counts")
    sender = ttnn.CoreCoord(0, 0)
    first, last = ttnn.CoreCoord(1, 0), ttnn.CoreCoord(2, 1)
    num_dests = (last.x - first.x + 1) * (last.y - first.y + 1)
    sender_cores = ttnn.CoreRangeSet([ttnn.CoreRange(sender, sender)])
    all_cores = ttnn.CoreRangeSet([ttnn.CoreRange(sender, last)])
    start = device.worker_core_from_logical_core(first)
    end = device.worker_core_from_logical_core(last)
    counts = ttnn.from_torch(
        torch.full((1, 1, 1, 512), -1, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Non-posted multicasts to several cores on each NOC, then a later kernel on the same core reads the counts.
    for noc in range(NUM_NOCS):
        first_xy, last_xy = (start, end) if noc == 0 else (end, start)  # NOC 1 runs the other way
        mcast_args = ttnn.RuntimeArgs()
        mcast_args[sender.x][sender.y] = [first_xy.x, first_xy.y, last_xy.x, last_xy.y, num_dests]
        run_one_kernel(device, "mcast_writer.cpp", sender_cores, all_cores, mcast_args, [], counts, noc=noc)

    read_args = ttnn.RuntimeArgs()
    read_args[sender.x][sender.y] = [counts.buffer_address()]
    output = run_one_kernel(
        device,
        "read_trid_counts.cpp",
        sender_cores,
        sender_cores,
        read_args,
        list(ttnn.TensorAccessorArgs(counts).get_compile_time_args()),
        counts,
    )

    words = (ttnn.to_torch(output).reshape(-1).to(torch.int64) & 0xFFFFFFFF).tolist()[: NUM_NOCS * NUM_IDS]
    nonzero = {f"noc{i // NUM_IDS} id{i % NUM_IDS}": w for i, w in enumerate(words) if w != 0}
    assert not nonzero, f"outstanding counts left by the previous kernel: {nonzero}"

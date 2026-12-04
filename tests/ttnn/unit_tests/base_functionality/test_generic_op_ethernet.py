# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Ethernet kernels through ttnn.generic_op: ttnn.experimental.ethernet lists a chip's Ethernet cores, an
EthernetConfigDescriptor places a kernel on them, and reload.read_core_l1 / write_core_l1 with core_type ETH reach
their L1. Slow dispatch only: fast dispatch refuses kernels on active Ethernet cores and does not launch them on idle
ones (generic_op raises), and on N300 its tunnel kernels own the active cores' L1. CI runs this file in the nightly
DIDT suite (syseng_didt_tests.yaml) with TT_METAL_SLOW_DISPATCH_MODE=1."""

import os

import pytest
import torch

import ttnn

MARKER = 0xE7E70001
KERNEL = "tests/tt_metal/tt_metal/test_kernels/misc/write_l1_marker.cpp"
COORD = ttnn.MeshCoordinate(0, 0)

pytestmark = pytest.mark.skipif(
    not os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"), reason="Ethernet cores need TT_METAL_SLOW_DISPATCH_MODE=1"
)


def _config(mesh_device, active):
    """RISC 0; on active cores with non-cooperative base firmware and one RISC the kernel must use NOC1."""
    eth = ttnn.experimental.ethernet
    info = eth.get_risc_info(mesh_device)
    noc1 = active and not info["active_fw_cooperative"] and info["active_eth_riscs"] == 1
    return eth.EthernetConfigDescriptor(
        eth_mode=eth.EthernetKernelMode.SENDER if active else eth.EthernetKernelMode.IDLE,
        noc=ttnn.NOC.RISCV_1_default if noc1 else ttnn.NOC.RISCV_0_default,
        processor=ttnn.DataMovementProcessor.RISCV_0,
    )


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 1), id="1x1")], indirect=True)
def test_ethernet_core_l1_round_trip(mesh_device):
    """write_core_l1 / read_core_l1 with core_type ETH address an Ethernet core's L1 by its logical coordinate."""
    cores = ttnn.experimental.ethernet.get_cores(mesh_device, COORD)
    if not cores:
        pytest.skip("no Ethernet cores")
    start, end = ttnn.experimental.ethernet.get_l1_range(mesh_device)
    assert start < end
    for i, core in enumerate(cores):
        words = [MARKER + i, ~(MARKER + i) & 0xFFFFFFFF]
        ttnn.experimental.reload.write_core_l1(
            mesh_device, core["logical"], start, words, COORD, core_type=ttnn.CoreType.ETH
        )
        got = ttnn.experimental.reload.read_core_l1(
            mesh_device, core["logical"], start, 4 * len(words), COORD, core_type=ttnn.CoreType.ETH
        )
        assert list(got) == words, f"eth channel {core['channel']}"


@pytest.mark.parametrize("mesh_device", [pytest.param((1, 1), id="1x1")], indirect=True)
def test_generic_op_runs_ethernet_kernel(mesh_device):
    """One generic_op launch with an Ethernet kernel per core kind (active, idle) writes a marker word into each
    core's unreserved L1."""
    cores = ttnn.experimental.ethernet.get_cores(mesh_device, COORD)
    if not cores:
        pytest.skip("no Ethernet cores")
    start, _ = ttnn.experimental.ethernet.get_l1_range(mesh_device)
    for core in cores:
        ttnn.experimental.reload.write_core_l1(
            mesh_device, core["logical"], start, [0], COORD, core_type=ttnn.CoreType.ETH
        )

    kernels = []
    for active in (True, False):
        group = [c for c in cores if c["active"] == active]
        if not group:
            continue
        rt = ttnn.RuntimeArgs()
        for c in group:
            rt[c["logical"].x][c["logical"].y] = [start, MARKER + c["channel"]]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL,
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c["logical"], c["logical"]) for c in group]),
                compile_time_args=[],
                runtime_args=rt,
                config=_config(mesh_device, active),
            )
        )
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=[])
    # generic_op takes an input and an output tensor; this kernel uses neither.
    io = [
        ttnn.from_torch(
            torch.zeros(32, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=mesh_device
        )
        for _ in range(2)
    ]
    ttnn.generic_op(io, program)
    ttnn.synchronize_device(mesh_device)

    for c in cores:
        got = ttnn.experimental.reload.read_core_l1(
            mesh_device, c["logical"], start, 4, COORD, core_type=ttnn.CoreType.ETH
        )
        kind = "active" if c["active"] else "idle"
        assert list(got) == [MARKER + c["channel"]], f"eth channel {c['channel']} ({kind})"
    for tensor in io:
        ttnn.deallocate(tensor)

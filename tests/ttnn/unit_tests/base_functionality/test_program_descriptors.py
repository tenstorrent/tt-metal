# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import ttnn


@pytest.mark.parametrize("legacy_args", [[], [("legacy.value", 3)]])
@pytest.mark.parametrize("blaze_args", [[], [("typed.value", 4)]])
def test_kernel_descriptor_named_compile_time_args(legacy_args, blaze_args):
    core = ttnn.CoreCoord(0, 0)
    kernel = ttnn.KernelDescriptor(
        kernel_source="kernel.cpp",
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        config=ttnn.DataMovementConfigDescriptor(),
        named_compile_time_args=legacy_args,
        blaze_named_compile_time_args=blaze_args,
    )

    assert kernel.named_compile_time_args == legacy_args
    assert kernel.blaze_named_compile_time_args == blaze_args


def test_kernel_descriptor_legacy_positional_constructor():
    core = ttnn.CoreCoord(0, 0)
    kernel = ttnn.KernelDescriptor(
        "kernel.cpp",
        ttnn.KernelDescriptor.SourceType.FILE_PATH,
        ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        [7],
        [("legacy.value", 3)],
        [],
        [],
        [9],
        None,
        ttnn.DataMovementConfigDescriptor(),
        [],
    )

    assert list(kernel.compile_time_args) == [7]
    assert list(kernel.common_runtime_args) == [9]
    assert kernel.named_compile_time_args == [("legacy.value", 3)]
    assert kernel.blaze_named_compile_time_args == []


def test_dram_config_descriptor():
    """The DRAM-core kernel config and a kernel descriptor that holds it; no device."""
    assert ttnn.DramConfigDescriptor().noc == ttnn.NOC.NOC_0
    config = ttnn.DramConfigDescriptor(noc=ttnn.NOC.NOC_1)
    assert config.noc == ttnn.NOC.NOC_1

    # Logical DRAM cores: CoreCoord(bank, endpoint).
    cores = [ttnn.CoreCoord(bank, 2) for bank in range(8)]
    kernel = ttnn.KernelDescriptor(
        kernel_source="kernel.cpp",
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
        config=config,
    )
    assert isinstance(kernel.config, ttnn.DramConfigDescriptor)
    assert kernel.config.noc == ttnn.NOC.NOC_1

    program = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
    for c in cores:
        program.kernels[0].runtime_args[c.x][c.y] = [1, 2, int(c.x)]
    assert list(program.kernels[0].runtime_args[7][2]) == [1, 2, 7]

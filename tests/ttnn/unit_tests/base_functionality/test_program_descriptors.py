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


def test_merge_compares_kernel_cores_per_core_type(expect_error):
    core = ttnn.CoreCoord(0, 0)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])

    def single_kernel(config):
        kernel = ttnn.KernelDescriptor(kernel_source="kernel.cpp", core_ranges=cores, config=config)
        return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])

    merged = ttnn.merge_program_descriptors(
        [single_kernel(ttnn.DataMovementConfigDescriptor()), single_kernel(ttnn.EthernetConfigDescriptor())]
    )
    assert len(merged.kernels) == 2, "Tensix (0,0) and Ethernet (0,0) are different cores"
    with expect_error(RuntimeError, "overlapping kernel core ranges"):
        ttnn.merge_program_descriptors(
            [single_kernel(ttnn.EthernetConfigDescriptor()), single_kernel(ttnn.EthernetConfigDescriptor())]
        )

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


def test_program_performance_descriptor_defaults():
    performance = ttnn.experimental.ProgramPerformanceDescriptor()

    # Nothing declared: unknown, not zero
    assert performance.dram_bytes_read is None
    assert performance.dram_bytes_written is None
    assert performance.flops is None
    assert performance.math_fidelity is None


def test_program_performance_descriptor_round_trip():
    performance = ttnn.experimental.ProgramPerformanceDescriptor(
        dram_bytes_read=7 << 30, dram_bytes_written=4096, flops=3 << 40, math_fidelity=ttnn.MathFidelity.LoFi
    )

    assert performance.dram_bytes_read == 7 << 30
    assert performance.dram_bytes_written == 4096
    assert performance.flops == 3 << 40
    assert performance.math_fidelity == ttnn.MathFidelity.LoFi

    performance.math_fidelity = None
    assert performance.math_fidelity is None
    performance.flops = None
    assert performance.flops is None
    performance.dram_bytes_written = 0
    assert performance.dram_bytes_written == 0


def test_program_performance_descriptor_is_experimental_only():
    # Passed to ttnn.generic_op, not carried by the descriptors
    assert not hasattr(ttnn, "ProgramPerformanceDescriptor")
    assert not hasattr(ttnn.ProgramDescriptor(), "performance")
    assert not hasattr(ttnn.MeshProgramDescriptor(), "performance")

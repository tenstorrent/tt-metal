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
    # ttnn.NOC has two names per value, and a value read back from C++ comes with the first one: compare values.
    assert ttnn.DramConfigDescriptor().noc.value == ttnn.NOC.NOC_0.value
    config = ttnn.DramConfigDescriptor(noc=ttnn.NOC.NOC_1)
    assert config.noc.value == ttnn.NOC.NOC_1.value

    # Logical DRAM cores: CoreCoord(bank, endpoint).
    cores = [ttnn.CoreCoord(bank, 2) for bank in range(8)]
    kernel = ttnn.KernelDescriptor(
        kernel_source="kernel.cpp",
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores]),
        config=config,
    )
    assert isinstance(kernel.config, ttnn.DramConfigDescriptor)
    assert kernel.config.noc.value == ttnn.NOC.NOC_1.value

    program = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
    for c in cores:
        program.kernels[0].runtime_args[c.x][c.y] = [1, 2, int(c.x)]
    assert list(program.kernels[0].runtime_args[7][2]) == [1, 2, 7]


def _one_kernel_program(config, core):
    kernel = ttnn.KernelDescriptor(
        kernel_source="kernel.cpp",
        core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]),
        config=config,
    )
    return ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])


def test_dram_config_descriptor_program_hash():
    """The noc of a DRAM kernel, and the kind of its config, are part of the program cache key; no device."""
    core = ttnn.CoreCoord(0, 2)

    def program_hash(config):
        return ttnn.compute_program_descriptor_hash(_one_kernel_program(config, core))

    noc_0 = program_hash(ttnn.DramConfigDescriptor(noc=ttnn.NOC.NOC_0))
    assert noc_0 == program_hash(ttnn.DramConfigDescriptor(noc=ttnn.NOC.NOC_0))
    assert noc_0 != program_hash(ttnn.DramConfigDescriptor(noc=ttnn.NOC.NOC_1))
    assert noc_0 != program_hash(ttnn.DataMovementConfigDescriptor(noc=ttnn.NOC.NOC_0))


def test_merge_program_descriptors_dram_and_worker_cores(expect_error):
    """Logical DRAM core (0, 2) and worker core (0, 2) are different cores; two DRAM kernels on one core overlap."""
    core = ttnn.CoreCoord(0, 2)
    dram = _one_kernel_program(ttnn.DramConfigDescriptor(), core)
    worker = _one_kernel_program(ttnn.DataMovementConfigDescriptor(), core)

    merged = ttnn.merge_program_descriptors([dram, worker])
    assert len(merged.kernels) == 2
    assert isinstance(merged.kernels[0].config, ttnn.DramConfigDescriptor)
    assert isinstance(merged.kernels[1].config, ttnn.DataMovementConfigDescriptor)

    overlap_error = "Cannot merge ProgramDescriptors with overlapping kernel core ranges"
    with expect_error(RuntimeError, overlap_error):
        ttnn.merge_program_descriptors([dram, _one_kernel_program(ttnn.DramConfigDescriptor(), core)])
    with expect_error(RuntimeError, overlap_error):
        ttnn.merge_program_descriptors([worker, _one_kernel_program(ttnn.DataMovementConfigDescriptor(), core)])

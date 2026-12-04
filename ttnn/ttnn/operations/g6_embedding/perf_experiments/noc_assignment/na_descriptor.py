# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""noc_assignment experiment: the op's descriptor with the reader/writer NoC assignment changed.

env NA_VARIANT:
  base        op descriptor untouched (reader NCRISC/NoC0, writer BRISC/NoC1)
  swap        reader NCRISC/NoC1, writer BRISC/NoC0 (op kernels unchanged; config only)
  same0       reader NoC0, writer NoC0 (both streams on NoC0)
  same1       reader NoC1, writer NoC1
  wsplit      reader NoC0, writer alternates its tile writes NoC1/NoC0 (kernels/na_writer.cpp)
  wsplit_swap reader NoC1, writer alternates NoC0/NoC1
  NA_SPLIT_PERIOD=P (wsplit*): every P-th tile goes on the writer's other NoC (default 2)
Nothing in the op tree changes; install() swaps the op module's descriptor builder."""

import os
from pathlib import Path

import ttnn
from ttnn.operations.g6_embedding import g6_embedding_program_descriptor as opd

KDIR = Path(__file__).parent / "kernels"
VARIANT = os.environ.get("NA_VARIANT", "base")

# (reader noc, writer noc, writer split)
_TABLE = {
    "base": (0, 1, False),
    "swap": (1, 0, False),
    "same0": (0, 0, False),
    "same1": (1, 1, False),
    "wsplit": (0, 1, True),
    "wsplit_swap": (1, 0, True),
}
_NOC = {0: ttnn.NOC.NOC_0, 1: ttnn.NOC.NOC_1}


def create_program_descriptor(input_tensor, weight, output_tensor, plan):
    desc, cores = opd.create_program_descriptor(input_tensor, weight, output_tensor, plan)
    if VARIANT == "base":
        return desc, cores
    rnoc, wnoc, split = _TABLE[VARIANT]
    rk, wk, ck = desc.kernels[0], desc.kernels[1], desc.kernels[2]
    writer_src = str(opd.KERNEL_DIR / "g6_embedding_writer.cpp")
    writer_ct = list(wk.compile_time_args)
    if split:
        writer_src = str(KDIR / "na_writer.cpp")
        writer_ct = writer_ct[:7] + [int(os.environ.get("NA_SPLIT_PERIOD", "2"))] + writer_ct[7:]
    all_cores = plan["all_cores"]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(opd.KERNEL_DIR / "g6_embedding_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=list(rk.compile_time_args),
            runtime_args=rk.runtime_args,
            defines=opd.ZONE_DEFINES,
            config=ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_1, _NOC[rnoc]),
        ),
        ttnn.KernelDescriptor(
            kernel_source=writer_src,
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=wk.runtime_args,
            defines=opd.ZONE_DEFINES,
            config=ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_0, _NOC[wnoc]),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(opd.KERNEL_DIR / "g6_embedding_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=list(ck.compile_time_args),
            runtime_args=ck.runtime_args,
            defines=opd.ZONE_DEFINES,
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=list(desc.cbs)), cores


def install():
    import importlib

    op = importlib.import_module("ttnn.operations.g6_embedding.g6_embedding")
    op.create_program_descriptor = create_program_descriptor
    op.patch_buffer_addresses = opd.patch_buffer_addresses
    op._descriptor_cache.clear()
    print(f"NA_INSTALL variant={VARIANT}", flush=True)

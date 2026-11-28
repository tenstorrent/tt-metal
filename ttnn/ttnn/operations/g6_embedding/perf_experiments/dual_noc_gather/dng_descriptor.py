# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""dual_noc_gather experiment descriptor: the op's descriptor with the dng_* kernels and a
gather_mode knob (env DNG_MODE: 0 baseline, 1 NCRISC alternates NoC0/NoC1, 2 BRISC gathers rows
[DNG_SPLIT, 32) on NoC1). Variant "op" (DNG_MODE=op) runs the op's own kernels untouched."""

import os
from pathlib import Path

import ttnn
from ttnn.operations.g6_embedding import g6_embedding_program_descriptor as opd

KDIR = Path(__file__).parent / "kernels"
MODE = os.environ.get("DNG_MODE", "0")
SPLIT = int(os.environ.get("DNG_SPLIT", "16"))
SPLIT_MAX_CHUNK_BYTES = int(os.environ.get("DNG_SPLIT_MAX_CHUNK_BYTES", "640"))


def create_program_descriptor(input_tensor, weight, output_tensor, plan):
    if MODE == "op":
        return opd.create_program_descriptor(input_tensor, weight, output_tensor, plan)
    if MODE == "auto":
        # Recommended: split the gather with BRISC/NoC1 when the row chunk is small (read-request
        # bound); keep the single-NoC gather for >= 1280 B chunks (measured +11..14% there).
        mode = 2 if plan["block_width_tiles"] * 64 <= SPLIT_MAX_CHUNK_BYTES else 0
    else:
        mode = int(MODE)
    assert plan["read_trid_depth"] == 0
    desc, cores = opd.create_program_descriptor(input_tensor, weight, output_tensor, plan)
    rk, wk, ck = desc.kernels[0], desc.kernels[1], desc.kernels[2]
    bwt = plan["block_width_tiles"]
    reader_ct = list(rk.compile_time_args)
    # op reader ct: [0..10], 11 = read_trid_depth, 12 = row_cb_depth, 13.. accessors
    reader_ct[11] = mode
    reader_ct[12] = SPLIT
    writer_ct = list(wk.compile_time_args)
    head, acc = writer_ct[:5], writer_ct[5:]
    writer_ct = (
        head
        + [
            mode,
            SPLIT,
            plan["block_tile_rows"],
            plan["tensor_rows_per_image"],
            plan["S"],
            weight.buffer_aligned_page_size(),
            plan["tile_bytes"] * bwt,
        ]
        + acc
        + list(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
    )
    w_addr = weight.buffer_address()
    writer_rt = ttnn.RuntimeArgs()
    for x, y in cores:
        writer_rt[x][y] = list(wk.runtime_args[x][y]) + [w_addr]
    all_cores = plan["all_cores"]
    if mode == 3:
        # Both RISCs read on both NoCs: dedicated mode gives both the same read cmd buf index on a NoC,
        # dynamic mode gives each RISC its own cmd bufs and counters.
        dyn = ttnn.NOC_MODE.DM_DYNAMIC_NOC
        rcfg = ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.RISCV_1_default, dyn)
        wcfg = ttnn.DataMovementConfigDescriptor(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.RISCV_0_default, dyn)
    else:
        rcfg, wcfg = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "dng_reader.cpp"),
            core_ranges=all_cores,
            compile_time_args=reader_ct,
            runtime_args=rk.runtime_args,
            defines=opd.ZONE_DEFINES,
            config=rcfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "dng_writer.cpp"),
            core_ranges=all_cores,
            compile_time_args=writer_ct,
            runtime_args=writer_rt,
            defines=opd.ZONE_DEFINES,
            config=wcfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "g6_embedding_compute.cpp"),
            core_ranges=all_cores,
            compile_time_args=list(ck.compile_time_args),
            runtime_args=ck.runtime_args,
            defines=opd.ZONE_DEFINES,
            config=ttnn.ComputeConfigDescriptor(),
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_cores, initial_value=0) for i in range(4)]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=list(desc.cbs)), cores


def patch_buffer_addresses(entry, input_tensor, weight, output_tensor):
    opd.patch_buffer_addresses(entry, input_tensor, weight, output_tensor)
    if MODE == "op":
        return
    descriptor, cores = entry
    w_addr = weight.buffer_address()
    wrt = descriptor.kernels[1].runtime_args
    for x, y in cores:
        wrt[x][y][4] = w_addr


def install():
    import importlib

    op = importlib.import_module("ttnn.operations.g6_embedding.g6_embedding")

    op.create_program_descriptor = create_program_descriptor
    op.patch_buffer_addresses = patch_buffer_addresses
    op._descriptor_cache.clear()
    print(f"DNG_INSTALL mode={MODE} split={SPLIT}", flush=True)

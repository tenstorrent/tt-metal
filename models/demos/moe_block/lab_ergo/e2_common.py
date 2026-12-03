# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E2 helpers: one-core generic_op programs for the per-route RMS norm micro benchmark."""
import json
import os
import struct

import torch
import ttnn

KDIR = "models/demos/moe_block/lab_ergo/kernels/"
CORE = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
LOG = os.path.join(os.path.dirname(__file__), "results", "e2_runlog.jsonl")


def fbits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def to_l1(device, t, dtype):
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(CORE, [t.shape[-2], t.shape[-1]], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def to_dram(device, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def backed_cb(idx, tensor, fmt, page):
    cb = ttnn.cb_descriptor_from_sharded_tensor(idx, tensor, core_ranges=CORE)
    cb.format_descriptors = [ttnn.CBFormatDescriptor(idx, fmt, page)]
    return cb


def plain_cb(idx, fmt, page, pages):
    return ttnn.CBDescriptor(
        total_size=page * pages, core_ranges=CORE, format_descriptors=[ttnn.CBFormatDescriptor(idx, fmt, page)]
    )


def rt(args):
    r = ttnn.RuntimeArgs()
    r[0][0] = list(args)
    return r


def compute_kernel(src, cta, fp32=True, fidelity=ttnn.MathFidelity.HiFi4, full_sync=False):
    return ttnn.KernelDescriptor(
        kernel_source=KDIR + src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=CORE,
        compile_time_args=list(cta),
        runtime_args=[],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity, fp32_dest_acc_en=fp32, dst_full_sync_en=full_sync, math_approx_mode=False
        ),
    )


def dm_kernel(src, cta, args, reader=True):
    return ttnn.KernelDescriptor(
        kernel_source=KDIR + src,
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=CORE,
        compile_time_args=list(cta),
        runtime_args=rt(args),
        config=ttnn.ReaderConfigDescriptor() if reader else ttnn.WriterConfigDescriptor(),
    )


def run(io_tensors, cbs, kernels):
    pd = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=[])
    mpd = ttnn.MeshProgramDescriptor()
    c = ttnn.MeshCoordinate(0, 0)
    mpd[ttnn.MeshCoordinateRange(c, c)] = pd
    ttnn.generic_op(io_tensors, mpd)


def log(rec):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")

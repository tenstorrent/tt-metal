# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DRAM bandwidth of one Blackhole chip (kernel dram_wr.cpp): N cores each write (or read) DRAM_BYTES of PB-byte
pages of an interleaved DRAM buffer, the banks round-robin, from the BRISC on NOC0 or the NCRISC on NOC1, plain or
posted writes. Aggregate GB/s = every core's bytes / (latest end - earliest start). On a multi-chip box: one chip
(TT_VISIBLE_DEVICES=0, a 1 x 1 mesh graph descriptor); TT_METAL_SLOW_DISPATCH_MODE=1 for the 12 x 10 grid. The
question it answers: how many GB/s of DRAM writes a chip takes - what high_bw_all_gather's routers' landing writes
and its local copy share."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ws_expert.bench_util import aiclk_mhz, crs, kpath
from models.demos.ws_expert.ws_expert import sharded_l1

BYTES = int(os.environ.get("DRAM_BYTES", str(16 << 20)))  # bytes a core
GRID = [(x, y) for y in range(10) for x in range(12)]


def cores_of(n):
    """n cores spread over the grid (every 120 / n-th)."""
    return [GRID[(i * len(GRID)) // n] for i in range(n)]


def dram_bw(mesh, n, PB, risc, posted, read):
    cores = cores_of(n)
    npages = max(1, BYTES // PB)
    src = sharded_l1(mesh, cores, [PB // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    st = sharded_l1(mesh, cores, [1, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    dram = ttnn.empty([npages * n, PB // 2], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [i]
    k = ttnn.KernelDescriptor(
        kernel_source=kpath("dram_wr.cpp"),
        core_ranges=crs(cores),
        compile_time_args=[
            npages,
            PB,
            src.buffer_address(),
            dram.buffer_address(),
            n,
            int(posted),
            int(read),
            st.buffer_address(),
        ],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(
            processor=ttnn.DataMovementProcessor.RISCV_0 if risc == 0 else ttnn.DataMovementProcessor.RISCV_1,
            noc=ttnn.NOC.NOC_0 if risc == 0 else ttnn.NOC.NOC_1,
        ),
    )
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = ttnn.ProgramDescriptor(
        kernels=[k], semaphores=[], cbs=[]
    )
    rates = []
    for _ in range(3):
        ttnn.generic_op([src, st, dram], mpd)
        ttnn.synchronize_device(mesh)
        s = (ttnn.to_torch(ttnn.get_device_tensors(st)[0]).to(torch.int64) & 0xFFFFFFFF).reshape(n, 4)
        span = int(s[:, 1].max() - s[:, 0].min())
        rates.append(n * npages * PB / (span / aiclk_mhz(0) * 1e3))
    del src, st, dram
    return sorted(rates)[1]


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_dram_bw(mesh_device):
    for PB in (15232, 2048):
        for what, read, posted in (("write", 0, 0), ("posted write", 0, 1), ("read", 1, 0)):
            for risc in (0, 1):
                row = {n: round(dram_bw(mesh_device, n, PB, risc, posted, read), 1) for n in (1, 2, 4, 8, 16, 32, 64)}
                logger.info(f"DRAMBW PB {PB} {what} NOC{risc}: GB/s by cores {row}")

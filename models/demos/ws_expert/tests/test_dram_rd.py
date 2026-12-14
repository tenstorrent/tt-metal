# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DRAM read bandwidth of one Blackhole chip shaped like the fold's routed-row reads (kernels/dram_rd.cpp): readers on
a core layout (rows01: the fold's 24 end cores, grid rows 0 and 1; spreadN: N cores spread over the grid; all: every
core), each reading DRAM_BYTES of PB-byte pages of an interleaved buffer (the banks round-robin) with at most INFLIGHT
pages outstanding, from the BRISC on NOC0, the NCRISC on NOC1, or both (half the pages each). Aggregate GB/s = bytes /
(latest end - earliest start; "late": from the latest start, without the launch skew). DRB_CFG:
"layout:noc:PB:inflight[:bank];..." (noc 0, 1 or 2 = both; bank 1: each reader reads one bank's pages). One chip
(TT_VISIBLE_DEVICES=0, a 1 x 1 mesh graph descriptor, TT_METAL_SLOW_DISPATCH_MODE=1)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ws_expert.bench_util import aiclk_mhz, crs, kpath
from models.demos.ws_expert.ws_expert import sharded_l1

BYTES = int(os.environ.get("DRAM_BYTES", str(16 << 20)))  # bytes a core
GRID = [(x, y) for y in range(10) for x in range(12)]


def layout(name):
    if name == "rows01":
        return [(x, y) for y in (0, 1) for x in range(12)]
    if name == "all":
        return list(GRID)
    n = int(name.removeprefix("spread"))
    return [GRID[(i * len(GRID)) // n] for i in range(n)]


def dram_rd(mesh, cores, noc, PB, inflight, bank=0):
    risc = [0, 1] if noc == 2 else [noc]
    nr = len(cores) * len(risc)
    nb = mesh.dram_grid_size().x
    assert not bank or nr % nb == 0, (nr, nb)
    npages = max(1, BYTES // PB // len(risc))
    dst = sharded_l1(mesh, cores, [PB // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    st = sharded_l1(mesh, cores, [2, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    dram = ttnn.empty([npages * nr, PB // 2], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh)
    kernels = []
    for j, r in enumerate(risc):
        rt = ttnn.RuntimeArgs()
        for i, (x, y) in enumerate(cores):
            rt[x][y] = [i * len(risc) + j]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=kpath("dram_rd.cpp"),
                core_ranges=crs(cores),
                compile_time_args=[npages, PB, dst.buffer_address(), dram.buffer_address(), nr, inflight]
                + [st.buffer_address() + 16 * j, bank, nb],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0 if r == 0 else ttnn.DataMovementProcessor.RISCV_1,
                    noc=ttnn.NOC.NOC_0 if r == 0 else ttnn.NOC.NOC_1,
                ),
            )
        )
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = ttnn.ProgramDescriptor(
        kernels=kernels, semaphores=[], cbs=[]
    )
    rates = []
    for _ in range(3):
        ttnn.generic_op([dst, st, dram], mpd)
        ttnn.synchronize_device(mesh)
        s = (ttnn.to_torch(ttnn.get_device_tensors(st)[0]).to(torch.int64) & 0xFFFFFFFF).reshape(len(cores), 8)
        s = torch.cat([s[:, 4 * j : 4 * j + 2] for j in range(len(risc))], 0)
        b = nr * npages * PB
        span, late = int(s[:, 1].max() - s[:, 0].min()), int(s[:, 1].max() - s[:, 0].max())
        rates.append((b / (span / aiclk_mhz(0) * 1e3), b / (late / aiclk_mhz(0) * 1e3)))
    del dst, st, dram
    return sorted(rates)[1]


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_dram_rd(mesh_device):
    for item in filter(None, os.environ.get("DRB_CFG", "rows01:0:7680:6").split(";")):
        lay, noc, PB, inf, *bank = item.split(":")
        bank = int(bank[0]) if bank else 0
        r, late = dram_rd(mesh_device, layout(lay), int(noc), int(PB), int(inf), bank)
        logger.info(f"DRB {lay} noc {noc} PB {PB} inflight {inf} bank {bank}: {r:.1f} GB/s (late {late:.1f})")

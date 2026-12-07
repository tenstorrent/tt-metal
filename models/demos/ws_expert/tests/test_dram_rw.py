# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Does a DRAM bank slow down when it is read and written at once? (kernel dram_rw.cpp, one Blackhole chip)

A reader core reads, a writer core writes, PB-byte pages in ONE bank. Cases: each alone; two readers (the bank's read
ceiling past one core); reader + writer uncoordinated - writer in another bank (control), same bank other addresses,
same bank same addresses; and a coordinated ring (writer fills a chunk, semaphore, reader reads it, credit back) on
the same addresses against the same handshake on other addresses / another bank. Per role GB/s over its own span
(in the uncoordinated cases the writer runs until the reader finishes).

Run on one chip: TT_VISIBLE_DEVICES=0, a 1 x 1 mesh graph descriptor. Environment: DRW_PB (page bytes, default 8192),
DRW_MB (MB the reader reads, default 64), DRW_RNOC / DRW_WNOC (reader / writer NoC, default 0 / 1), DRW_REPS (3)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ws_expert.bench_util import aiclk_mhz, crs, kpath
from models.demos.ws_expert.ws_expert import noc, sharded_l1

PB = int(os.environ.get("DRW_PB", "8192"))
NPAGES = int(os.environ.get("DRW_MB", "64")) * (1 << 20) // PB
RNOC = int(os.environ.get("DRW_RNOC", "0"))
WNOC = int(os.environ.get("DRW_WNOC", "1"))
REPS = int(os.environ.get("DRW_REPS", "3"))
WIN, C, NT = 64, 4, 4
CORES = {"r": (0, 0), "w": (1, 0), "r2": (2, 0), "w2": (3, 0)}


def role(name, bank, off, mode, peer=None, nc=None):
    return dict(name=name, rd=name.startswith("r"), bank=bank, off=off, mode=mode, peer=peer, nc=nc)


CASES = {
    "read alone": [role("r", 0, 0, 0)],
    "2 readers, same bank": [role("r", 0, 0, 0), role("r2", 0, WIN, 0)],
    "write alone": [role("w", 0, WIN, 0)],
    "2 readers, same bank, one on the other NoC": [role("r", 0, 0, 0), role("r2", 0, WIN, 0, nc=1 - RNOC)],
    "2 writers, same bank": [role("w", 0, WIN, 0), role("w2", 0, 2 * WIN, 0)],
    "2 writers, same bank, one on the other NoC": [role("w", 0, WIN, 0), role("w2", 0, 2 * WIN, 0, nc=1 - WNOC)],
    "read + write, same bank, same NoC": [role("r", 0, 0, 1, "w"), role("w", 0, WIN, 1, "r", nc=RNOC)],
    "read + write, other bank": [role("r", 0, 0, 1, "w"), role("w", 1, WIN, 1, "r")],
    "read + write, same bank, other addresses": [role("r", 0, 0, 1, "w"), role("w", 0, WIN, 1, "r")],
    "read + write, same bank, same addresses": [role("r", 0, 0, 1, "w"), role("w", 0, 0, 1, "r")],
    "ring, same addresses": [role("r", 0, 0, 2, "w"), role("w", 0, 0, 2, "r")],
    "ring, same bank, other addresses": [role("r", 0, 2 * WIN, 2, "w"), role("w", 0, 0, 2, "r")],
    "ring, other bank": [role("r", 1, 0, 2, "w"), role("w", 0, 0, 2, "r")],
}


def run_once(mesh, roles, dram, buf, st):
    kernels = []
    for r in roles:
        x, y = CORES[r["name"]]
        px, py = noc(mesh, *CORES[r["peer"]]) if r["peer"] else noc(mesh, x, y)
        rt = ttnn.RuntimeArgs()
        rt[x][y] = [px, py, st.buffer_address()]
        nc = r["nc"] if r["nc"] is not None else (RNOC if r["rd"] else WNOC)
        ct = [0 if r["rd"] else 1, PB, r["bank"], r["off"], WIN, NPAGES, r["mode"], buf.buffer_address(), 0, C]
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=kpath("dram_rw.cpp"),
                core_ranges=crs([(x, y)]),
                compile_time_args=ct + [dram.buffer_address()],
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0,
                    noc=ttnn.NOC.NOC_0 if nc == 0 else ttnn.NOC.NOC_1,
                ),
            )
        )
    mpd = ttnn.MeshProgramDescriptor()
    mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = ttnn.ProgramDescriptor(
        kernels=kernels, semaphores=[], cbs=[]
    )
    ttnn.generic_op([dram, buf, st], mpd)
    ttnn.synchronize_device(mesh)
    s = (ttnn.to_torch(ttnn.get_device_tensors(st)[0]).to(torch.int64) & 0xFFFFFFFF).reshape(len(CORES), 16)
    mhz = aiclk_mhz(0)
    out = {}
    for r in roles:
        i = list(CORES).index(r["name"])
        span = int((s[i, 1] - s[i, 0]) & 0xFFFFFFFF)
        out[r["name"]] = int(s[i, 2]) * PB / (span / mhz * 1e3)
    return out


def run_case(mesh, roles, dram, buf):
    """Median of REPS runs, each with freshly zeroed state words."""
    reps = []
    for _ in range(REPS):
        st = sharded_l1(mesh, list(CORES.values()), [1, 16], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
        reps.append(run_once(mesh, roles, dram, buf, st))
        del st
    return {k: sorted(o[k] for o in reps)[len(reps) // 2] for k in reps[0]}, aiclk_mhz(0)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_dram_rw(mesh_device):
    cores = list(CORES.values())
    g = mesh_device.dram_grid_size()
    nbanks = g.x * g.y
    # 3 windows a bank (bank-local pages p < 3 WIN: interleaved pages bank + p * nbanks)
    dram = ttnn.empty(
        [3 * WIN * nbanks, PB // 2], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device
    )
    buf = sharded_l1(mesh_device, cores, [NT * C * PB // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    logger.info(
        f"DRW page {PB} B, {NPAGES * PB >> 20} MB a reader, window {WIN} pages, ring chunk {C} pages "
        f"({WIN // C} slots, {NT} in flight), reader NOC{RNOC} writer NOC{WNOC}, {nbanks} banks"
    )
    for name, roles in CASES.items():
        rates, mhz = run_case(mesh_device, roles, dram, buf)
        txt = ", ".join(f"{'read' if k.startswith('r') else 'write'}({k}) {v:.1f}" for k, v in rates.items())
        logger.info(f"DRW {name:42s}: {txt}; sum {sum(rates.values()):.1f} GB/s (AICLK {mhz})")

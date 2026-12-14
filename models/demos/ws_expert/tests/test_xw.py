# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The stream's result-row writes on one Blackhole chip, two ways (kernels xw_*.cpp):

- direct (the stream's QY today): each of the 100 group cores (the 5 x 5 rectangles at logical columns 1-5 / 7-11,
  rows 0-4 / 5-9) writes its column slice of every result row (256 B; row 4 of a rectangle 512 B) straight to the
  row's DRAM page, posted, on NOC1.
- coll: the slices go into the L1 staging of one of 8 row collectors (the bank's Metal-optimal NOC1 worker, moved into
  the free logical columns 0 / 6), tile t of a group to collector 4 side + t % 4; each collector writes whole rows
  (7680 B) on NOC1 and returns the slots.

Each group writes XW_NE experts of 576 rows (18 tiles of 32), 4 XW_NE 576 rows in all; the rate is their bytes over
the span (earliest start to latest end). Destination layouts: side (random pages of the group's half of the banks,
0-3 west / 4-7 east, the stream's side rows) or own (tile t's rows in its collector's bank, in order). XW_CFG
"mode:layout[:nsl[:sink]];..." (mode direct / coll, or both / bothc: direct / coll together with the stream's x
gather (test_xrd direct, NOC0, 6 reads in flight, on the row-4 cores' BRISC), rated on both traffics' bytes; nsl: staging slots a group a collector; sink: the collectors write nothing). XW_CHECK=1
reads the result buffer back and checks every slice. One chip (TT_VISIBLE_DEVICES=0, a 1 x 1 mesh graph descriptor,
TT_METAL_SLOW_DISPATCH_MODE=1)."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ws_expert.bench_util import aiclk_mhz, crs, kpath
from models.demos.ws_expert.tests.test_xrd import run_direct as gather
from models.demos.ws_expert.tests.test_xrd import setup as gather_setup
from models.demos.ws_expert.ws_expert import noc, sharded_l1

NE = int(os.environ.get("XW_NE", "160"))
G, M, ROWB, NCY = 4, 576, 7680, 4
NT = NE * M // 32
ORIG = ((1, 0), (1, 5), (7, 0), (7, 5))
PROD = [(ox + c, oy + r) for ox, oy in ORIG for c in range(5) for r in range(5)]  # group i // 25, j = 5 c + r
SEG = [512 if j % 5 == 4 else 256 for j in range(25)]
OFF = [sum(SEG[:j]) for j in range(25)]
TOTAL = G * NT * 32


def collectors(mesh):
    """The 8 banks' Metal-optimal NOC1 workers, moved into the free logical columns (0 west, 6 east)."""
    a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1, ttnn.MeshCoordinate(0, 0))
    out = []
    for b in range(8):
        x, y = (0 if a[b].x <= 3 else 6), a[b].y
        while (x, y) in out:
            y = (y + 1) % 10
        out.append((x, y))
    return out


def stamps(t, n):
    s = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.int64) & 0xFFFFFFFF
    return s.reshape(n, 4)


def dest_pages(layout):
    """[G, NT, 32] result page of each row (row id (g NT + t) 32 + r)."""
    gen = torch.Generator().manual_seed(2)
    pages = torch.zeros(G, NT, 32, dtype=torch.int64)
    if layout == "side":
        for sd in (0, 1):
            d = torch.randperm(2 * NT * 32, generator=gen).reshape(2, NT, 32)
            pages[2 * sd : 2 * sd + 2] = (d >> 2) * 8 + 4 * sd + (d & 3)
    else:
        nxt = [0] * 8
        for g in range(G):
            for t in range(NT):
                b = 4 * (g // 2) + t % NCY
                pages[g, t] = 8 * torch.arange(nxt[b], nxt[b] + 32) + b
                nxt[b] += 32
    return pages


_CACHE = {}


def dram(mesh, data):
    return ttnn.from_torch(data, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def run(mesh, out, mode, layout, nsl, sink):
    if layout not in _CACHE:
        p = dest_pages(layout)
        _CACHE[layout] = (p, dram(mesh, p.reshape(G * NT, 32).to(torch.int32)))
    _, dl = _CACHE[layout]
    coll = collectors(mesh)
    assert all(x == 0 for x, _ in coll[:4]) and all(x == 6 for x, _ in coll[4:]), coll
    assert not set(coll) & set(PROD), coll
    u32 = lambda cores, rows: sharded_l1(mesh, cores, [rows, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    src, dbuf, cred, pst = u32(PROD, 2 * 32 * 512 // 16), u32(PROD, 16), u32(PROD, NCY), u32(PROD, 1)
    stage, arr, cdb, cst = u32(coll, 2 * nsl * 32 * ROWB // 16), u32(coll, 2 * nsl), u32(coll, 16), u32(coll, 1)
    m = int(mode == "coll")
    pack = lambda xy: xy[0] | (xy[1] << 16)
    cxy = [pack(noc(mesh, *c)) for c in coll]
    prt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(PROD):
        g, j = divmod(i, 25)
        prt[x][y] = [g, j, SEG[j], OFF[j], g % 2] + cxy[4 * (g // 2) : 4 * (g // 2) + 4]
    dm = ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1)
    ks = [
        ttnn.KernelDescriptor(
            kernel_source=kpath("xw_prod.cpp"),
            core_ranges=crs(PROD),
            compile_time_args=[m, NT, ROWB, out.buffer_address(), dl.buffer_address(), src.buffer_address()]
            + [dbuf.buffer_address(), cred.buffer_address(), stage.buffer_address(), nsl, arr.buffer_address()]
            + [pst.buffer_address(), NCY, TOTAL],
            runtime_args=prt,
            config=dm,
        )
    ]
    ts = [src, dbuf, cred, pst]
    sts = [(pst, PROD)]
    if m:
        crt = ttnn.RuntimeArgs()
        for b, (x, y) in enumerate(coll):
            sd = b // 4
            crt[x][y] = [b, b % 4, 2 * sd, 2 * sd + 1] + [pack(noc(mesh, *PROD[i])) for i in range(50 * sd, 50 * sd + 50)]
        ks.append(
            ttnn.KernelDescriptor(
                kernel_source=kpath("xw_coll.cpp"),
                core_ranges=crs(coll),
                compile_time_args=[NT, ROWB, out.buffer_address(), dl.buffer_address(), stage.buffer_address(), nsl]
                + [arr.buffer_address(), cred.buffer_address(), cst.buffer_address(), NCY, int(sink)]
                + [cdb.buffer_address(), TOTAL, 25],
                runtime_args=crt,
                config=dm,
            )
        )
        ts += [stage, arr, cdb, cst]
        sts.append((cst, coll))
    return ks, ts, sts, dl


def check(out, layout):
    p, _ = _CACHE[layout]
    o = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).to(torch.int64) & 0xFFFFFFFF
    rid = torch.arange(TOTAL, dtype=torch.int64).reshape(G, NT, 32)
    bad = 0
    for j in range(25):
        bad += int((o[p.reshape(-1), OFF[j] // 4] != (rid.reshape(-1) * 32 + j)).sum())
    return bad


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_xw(mesh_device):
    mesh = mesh_device
    do_check = os.environ.get("XW_CHECK") == "1"
    if not do_check:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([TOTAL + 8, ROWB // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
        )
    gx = None
    for item in filter(None, os.environ.get("XW_CFG", "direct:side;coll:own:2").split(";")):
        mode, layout, *rest = item.split(":")
        withx = mode in ("both", "bothc")
        mode = {"both": "direct", "bothc": "coll"}.get(mode, mode)
        if withx and gx is None:
            gx = gather_setup(mesh)
        nbytes = TOTAL * ROWB * (2 if withx else 1)
        nsl = int(rest[0]) if rest else 2
        sink = len(rest) > 1 and rest[1] == "1"
        rates = []
        for rep in range(1 if do_check else 3):
            if do_check:  # (a zeroed result buffer for every checked run)
                out = dram(mesh, torch.zeros(TOTAL + 8, ROWB // 4, dtype=torch.int32))
            ks, ts, sts, dl = run(mesh, out, mode, layout, nsl, sink)
            if withx:
                gk, gt, gs = gather(mesh, gx[0], gx[1], gx[2], 0, 6)
                ks, ts, sts = ks + gk, ts + gt, sts + gs
            mpd = ttnn.MeshProgramDescriptor()
            mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = ttnn.ProgramDescriptor(
                kernels=ks, semaphores=[], cbs=[]
            )
            ttnn.generic_op([out, dl] + ([gx[1]] if withx else []) + ts, mpd)
            ttnn.synchronize_device(mesh)
            starts, ends = [], []
            for t, cores in sts:
                s = stamps(t, len(cores))
                assert (s[:, 3] > 0).all(), f"XW {item}: a core did not stamp"
                starts += s[:, 0].tolist()
                ends += s[:, 1].tolist()
            span = max(ends) - min(starts)
            mhz = aiclk_mhz(0)
            bad = check(out, layout) if do_check and not sink else -1
            rates.append((nbytes / (span / mhz * 1e3), span / mhz / 1e3, bad))
            for t in ts:
                ttnn.deallocate(t)
            if do_check:
                ttnn.deallocate(out)
        r = sorted(rates)[len(rates) // 2]
        logger.info(
            f"XW {item}: {r[0]:.1f} GB/s, {r[1]:.3f} ms for {nbytes / 1e9:.2f} GB (NE {NE}); slice mismatches "
            f"{[x[2] for x in rates]}"
        )

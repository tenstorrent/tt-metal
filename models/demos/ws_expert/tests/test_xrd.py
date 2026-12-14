# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""The stream's x gather on one Blackhole chip, two ways (kernels xr_*.cpp):

- direct (the stream today): each of the 20 row-4 tilize cores (rows 4 / 9 of the 5 x 5 group rectangles at logical
  columns 1-5 / 7-11) reads piece c (1536 B) of each of its group's rows from the interleaved x.
- bank: one reader a DRAM bank, next to it (Metal's optimal worker for the bank on the chosen NoC, moved into the free
  logical columns 0 / 6), reads whole rows (7680 B pages) of its own bank and writes their 5 pieces into the ring of
  the row's group's 5 tilize cores; one counter a 32-row block on each tilize core (any reader increments it by the
  rows it delivered), credits back to every reader.

Each group runs XR_NE experts of XR_M rows (random distinct tokens of T, sorted), so 4 XR_NE XR_M rows in all; the
rate is their bytes (7680 B a row) over the span (earliest start to latest end; "late": from the latest start). Every
consumer's XOR of its pieces' first words is checked against the host. XR_CFG "mode:place:rnoc:wnoc:infl:ring;..."
(mode direct / bank / dsel; place adj0 / adj1: the NoC whose bank table places the readers; dsel: direct from a
two-copy x, banks 0-3 and 4-7, place near / far: the west groups read the west copy / the east one). One chip (TT_VISIBLE_DEVICES=0,
a 1 x 1 mesh graph descriptor, TT_METAL_SLOW_DISPATCH_MODE=1)."""

import os

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.demos.ws_expert.bench_util import aiclk_mhz, crs, kpath
from models.demos.ws_expert.ws_expert import noc, sharded_l1

T = int(os.environ.get("XR_T", "31250"))
M = int(os.environ.get("XR_M", "576"))
NE = int(os.environ.get("XR_NE", "160"))
G, NPC, PB, PIECE = 4, 5, 7680, 1536
CONS = [(x0 + c, y) for x0, y in ((1, 4), (1, 9), (7, 4), (7, 9)) for c in range(NPC)]  # group g = index // 5


def l1_data(mesh, cores, data):
    """HEIGHT_SHARDED uint32 L1 tensor, shard i = data[i] ([rows, 4] int32 each, same shape)."""
    rows = data[0].shape[0]
    mem = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs(cores), [rows, 4], ttnn.ShardOrientation.ROW_MAJOR)
    )
    return ttnn.from_torch(torch.cat(data, 0), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mem)


def setup(mesh):
    gen = torch.Generator().manual_seed(1)
    tok = torch.stack(
        [torch.cat([torch.randperm(T, generator=gen)[:M].sort().values for _ in range(NE)]) for _ in range(G)]
    )  # [G, NE M]
    x = torch.zeros(T, PB // 4, dtype=torch.int32)
    t = torch.arange(T, dtype=torch.int32)
    for c in range(NPC):
        x[:, c * PIECE // 4] = t * 8 + c
    xt = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    want = [int(np.bitwise_xor.reduce((tok[g] * 8 + c).numpy())) for g in range(G) for c in range(NPC)]
    return tok, xt, want


def readers(mesh, place, nb):
    noc_ = ttnn.NOC.NOC_0 if place == "adj0" else ttnn.NOC.NOC_1
    a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc_, ttnn.MeshCoordinate(0, 0))
    out = []
    for b in range(nb):
        x, y = a[b].x, a[b].y
        x = 0 if x <= 3 else 6  # (the free columns: logical 0 west, 6 east)
        while (x, y) in out:
            y = (y + 1) % 10
        out.append((x, y))
    return out


def stamps(t, n):
    s = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).to(torch.int64) & 0xFFFFFFFF
    return s.reshape(n, 4)


_X2 = []


def x2(mesh):
    """Two copies of x: token t at page 8 (t / 4) + t % 4 (banks 0-3) and + 4 (banks 4-7)."""
    if not _X2:
        n = 8 * (-(-T // 4))
        x = torch.zeros(n, PB // 4, dtype=torch.int32)
        t = torch.arange(T)
        for off in (0, 4):
            p = 8 * (t // 4) + off + t % 4
            for c in range(NPC):
                x[p, c * PIECE // 4] = (t * 8 + c).to(torch.int32)
        _X2.append(ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    return _X2[0]


def run_direct(mesh, tok, xt, want, rnoc, infl, sel=None):
    n = NE * M
    lists = l1_data(mesh, CONS, [tok[i // NPC].to(torch.int32).reshape(-1, 4) for i in range(len(CONS))])
    buf = sharded_l1(mesh, CONS, [infl * PIECE // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    st = sharded_l1(mesh, CONS, [1, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(CONS):
        west = i // NPC < 2
        rt[x][y] = [n, i % NPC, i, 0 if west == (sel == "near") else 4]
    xb = x2(mesh).buffer_address() if sel else xt.buffer_address()
    k = ttnn.KernelDescriptor(
        kernel_source=kpath("xr_direct.cpp"),
        core_ranges=crs(CONS),
        compile_time_args=[PB, PIECE, xb, infl, rnoc, lists.buffer_address(), buf.buffer_address(), st.buffer_address(), int(bool(sel))],
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    return [k], [lists, buf, st], [(st, CONS)]


def run_bank(mesh, tok, xt, want, place, rnoc, wnoc, infl, R, ko=0):
    nb = mesh.dram_grid_size().x
    rd = readers(mesh, place, nb)
    assert not set(rd) & set(CONS), rd
    NBLK, nblks = R // 32, NE * M // 32
    g_, s_ = torch.meshgrid(torch.arange(G), torch.arange(NE * M), indexing="ij")
    g_, s_, t_ = g_.reshape(-1), s_.reshape(-1), tok.reshape(-1).to(torch.int64)
    key = ((s_ // 32) * G + g_) * (NE * M) + s_
    ents = []
    for b in range(nb):
        m = t_ % nb == b
        o = torch.argsort(key[m])
        e = torch.stack([t_[m][o], (g_[m][o] << 24) | s_[m][o]], 1).to(torch.int32).reshape(-1)
        ents.append(e)
    mx = max(len(e) for e in ents)
    mx = -(-mx // 4) * 4
    lists = l1_data(mesh, rd, [torch.cat([e, torch.zeros(mx - len(e), dtype=torch.int32)]).reshape(-1, 4) for e in ents])
    buf = sharded_l1(mesh, rd, [infl * PB // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    cred = sharded_l1(mesh, rd, [len(CONS), 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    rst = sharded_l1(mesh, rd, [1, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    ring = sharded_l1(mesh, CONS, [R * PIECE // 16, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    cnt = sharded_l1(mesh, CONS, [NBLK, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    cst = sharded_l1(mesh, CONS, [1, 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, torch.int32)
    pack = lambda xy: xy[0] | (xy[1] << 16)
    cxy = [pack(noc(mesh, *c)) for c in CONS]
    rxy = [pack(noc(mesh, *r)) for r in rd]
    rrt, crt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for j, (x, y) in enumerate(rd):
        rrt[x][y] = [len(ents[j]) // 2, j] + cxy
    for i, (x, y) in enumerate(CONS):
        crt[x][y] = [i] + rxy
    kr = ttnn.KernelDescriptor(
        kernel_source=kpath("xr_reader.cpp"),
        core_ranges=crs(rd),
        compile_time_args=[PB, PIECE, NPC, xt.buffer_address(), infl, rnoc, wnoc, ring.buffer_address(), R, NBLK]
        + [cnt.buffer_address(), cred.buffer_address(), lists.buffer_address(), buf.buffer_address(), rst.buffer_address()]
        + [len(CONS), G, ko],
        runtime_args=rrt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    kc = ttnn.KernelDescriptor(
        kernel_source=kpath("xr_cons.cpp"),
        core_ranges=crs(CONS),
        compile_time_args=[nblks, NBLK, cnt.buffer_address(), ring.buffer_address(), R, PIECE, nb, cred.buffer_address(), wnoc, cst.buffer_address(), ko & 1],
        runtime_args=crt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    logger.info(f"XRD readers {rd} (banks {nb}, rows a reader {[len(e) // 2 for e in ents]})")
    sts = [(rst, rd)] if ko & 1 else [(rst, rd), (cst, CONS)]
    return [kr, kc], [lists, buf, cred, rst, ring, cnt, cst], sts, (cred, cnt)


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_xrd(mesh_device):
    mesh = mesh_device
    tok, xt, want = setup(mesh)
    nbytes = G * NE * M * PB
    for item in filter(None, os.environ.get("XR_CFG", "direct:-:1:-:6:-;bank:adj1:1:1:6:128").split(";")):
        mode, place, rnoc, wnoc, infl, R, *ko = item.split(":")
        rates = []
        for rep in range(3):
            if mode in ("direct", "dsel"):
                ks, ts, sts = run_direct(mesh, tok, xt, want, int(rnoc), int(infl), place if mode == "dsel" else None)
                zero = ()
            else:
                ks, ts, sts, zero = run_bank(mesh, tok, xt, want, place, int(rnoc), int(wnoc), int(infl), int(R), int(ko[0]) if ko else 0)
            mpd = ttnn.MeshProgramDescriptor()
            mpd[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(0, 0))] = ttnn.ProgramDescriptor(
                kernels=ks, semaphores=[], cbs=[]
            )
            ttnn.generic_op([xt] + ts, mpd)
            ttnn.synchronize_device(mesh)
            starts, ends, bad = [], [], 0
            for t, cores in sts:
                s = stamps(t, len(cores))
                starts += s[:, 0].tolist()
                ends += s[:, 1].tolist()
                for i in range(len(cores)):  # consumers (id 0x10001 + i): checksums
                    if int(s[i, 3]) > 0x10000:
                        bad += int(s[i, 2]) != (want[int(s[i, 3]) - 0x10001] & 0xFFFFFFFF)
            span, late = max(ends) - min(starts), max(ends) - max(starts)
            mhz = aiclk_mhz(0)
            rates.append((nbytes / (span / mhz * 1e3), nbytes / (late / mhz * 1e3), span / mhz / 1e3, bad))
            for t in ts:
                ttnn.deallocate(t)
        r = sorted(rates)[1]
        logger.info(
            f"XRD {item}: {r[0]:.1f} GB/s (late {r[1]:.1f}), {r[2]:.3f} ms for {nbytes / 1e9:.2f} GB; checksum mismatches "
            f"{[x[3] for x in rates]}"
        )

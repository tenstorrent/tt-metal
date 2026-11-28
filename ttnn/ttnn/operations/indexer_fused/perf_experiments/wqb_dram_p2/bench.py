# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""wq_b DRAM stream alone on indexer_fused's 64 Q cores (logical (0..7, 1..8)), every chip of the mesh.

Variant = per Q core, per RISC (NCRISC / BRISC, each with its NoC): which k-rows it reads, the column map, rows per
barrier. Landing: the core's whole wq_b share (Kt x C tiles) in an L1 height-sharded tensor (one shard per Q core),
read back for the bit-exact check.
"""

import importlib
from pathlib import Path

torch = importlib.import_module("torch")
import ttnn

K = Path(__file__).parent / "kernels"
QX, QY = 8, 8
NQ = QX * QY


def _rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _ta(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


class Geo:
    def __init__(self, mesh, Kt, Nq_t, banks):
        self.Kt, self.Nq_t, self.banks = Kt, Nq_t, banks
        self.C = Nq_t // NQ
        self.q_cores = [ttnn.CoreCoord(x, 1 + y) for y in range(QY) for x in range(QX)]
        self.per_bank = Nq_t // banks

    def n0(self, i, cmap, perm=None):
        """cmap: contiguous | bank_stride (core i -> bank perm[i // 8] when per_bank == 2 * 8)."""
        if cmap == "contiguous":
            return i * self.C
        b = i * self.C // self.per_bank
        if perm is not None:
            b = perm[b]
        return (i * self.C % self.per_bank) * self.banks + b


def make_tensors(mesh, Kt, Nq_t, seed=0):
    g = torch.Generator().manual_seed(seed)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    w = ttnn.from_torch(
        torch.randn((Kt * 32, Nq_t * 32), generator=g),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    C = Nq_t // NQ
    shard = [Kt * C * 32, 32]
    l1 = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_rect(0, 1, QX - 1, QY), shard, ttnn.ShardOrientation.ROW_MAJOR),
    )
    land = ttnn.from_torch(
        torch.zeros((NQ * shard[0], 32)),
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=l1,
        mesh_mapper=rep,
    )
    return w, land


def _tiles(x2d):
    h, w = x2d.shape[-2:]
    return x2d.reshape(h // 32, 32, w // 32, 32).permute(0, 2, 1, 3)  # [ht, wt, 32, 32]


def expected(w, geo, plan):
    wt = _tiles(ttnn.to_torch(ttnn.get_device_tensors(w)[0]).float())
    out = []
    for i in range(NQ):
        p = plan[i]
        if p.get("runs"):
            bank, s0, runs, rt = p["runs"]
            pages = [(s0 + k) * geo.banks + bank for k in range(runs * rt)]
            out.append(torch.stack([wt[pg // geo.Nq_t, pg % geo.Nq_t] for pg in pages]))
            continue
        n = [p["n0"] + j * p["stride"] for j in range(geo.C)]
        out.append(torch.stack([wt[r, c] for r in range(geo.Kt) for c in n]))
    return out


def check(w, land, geo, plan):
    exp = expected(w, geo, plan)
    errs = []
    for d, t in enumerate(ttnn.get_device_tensors(land)):
        got = _tiles(ttnn.to_torch(t).float()).reshape(NQ, -1, 32, 32)
        bad = [i for i in range(NQ) if not torch.equal(got[i, : exp[i].shape[0]], exp[i])]
        if bad:
            errs.append(f"chip {d}: {len(bad)} cores wrong, first {bad[:4]}")
    return errs


def plan_of(geo, var):
    """Per Q core: dict(n0, stride, ncrisc=(mod, val), brisc=(mod, val), row0) or runs."""
    cmap = var.get("cmap", "bank_stride")
    stride = 1 if cmap == "contiguous" else geo.banks
    perm = var.get("perm")
    plan = []
    for i in range(NQ):
        qrow = i // QX
        n0 = geo.n0(i, cmap, perm)
        mode = var.get("mode", "ncrisc")
        if callable(mode):
            mode = mode(i, qrow, n0 % geo.banks)
        nc_noc, br_noc = var.get("ncrisc_noc", ttnn.NOC.NOC_0), var.get("brisc_noc", ttnn.NOC.NOC_1)
        if mode == "ncrisc1":
            mode, nc_noc, br_noc = "ncrisc", ttnn.NOC.NOC_1, ttnn.NOC.NOC_0
        if mode == "brisc0":
            mode, nc_noc, br_noc = "brisc", ttnn.NOC.NOC_1, ttnn.NOC.NOC_0
        if mode == "ncrisc":
            nc, br = (1, 0), (0, 0)
        elif mode == "brisc":
            nc, br = (0, 0), (1, 0)
        elif mode == "split":
            nc, br = (2, 0), (2, 1)
        elif mode == "idle":
            nc, br = (0, 0), (0, 0)
        else:
            raise ValueError(mode)
        row0 = (i * var.get("stagger", 0)) % geo.Kt
        e = dict(n0=n0, stride=stride, ncrisc=nc, brisc=br, row0=row0, ncrisc_noc=nc_noc, brisc_noc=br_noc)
        ports = var.get("ports", {})
        if n0 % geo.banks in ports:
            x, y = ports[n0 % geo.banks]
            e["port"] = (y << 6) | x
        if var.get("runs"):
            rt = var["runs"]
            share = geo.Kt * geo.C
            e["runs"] = (qrow if perm is None else perm[qrow], (i % QX) * share, share // rt, rt)
        plan.append(e)
    return plan


def build(mesh, geo, w, land, var):
    plan = plan_of(geo, var)
    stride = plan[0]["stride"]
    tile = ttnn.tile_size(ttnn.bfloat8_b)
    runs_mode = 1 if var.get("runs") else 0
    run_tiles = var.get("runs", 1)
    kernels = []
    for risc, key in ((ttnn.DataMovementProcessor.RISCV_1, "ncrisc"), (ttnn.DataMovementProcessor.RISCV_0, "brisc")):
        for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
            idx = [i for i in range(NQ) if plan[i][key + "_noc"] == noc]
            if not any(plan[i][key][0] for i in idx):
                continue
            rt = ttnn.RuntimeArgs()
            for i in idx:
                c, p = geo.q_cores[i], plan[i]
                mod, val = p[key]
                if runs_mode:
                    bank, s0, runs, _ = p["runs"]
                    rt[c.x][c.y] = [bank, mod, s0, runs, 0] if mod else [0, 0, 0, 0, 0]
                else:
                    rt[c.x][c.y] = [p["n0"], mod, val, p["row0"], p.get("port", 0)]
            rows_per_barrier = var.get("barrier_rows", 4)
            if var.get("mode") == "split" and rows_per_barrier:
                rows_per_barrier = max(1, rows_per_barrier // 2)
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(K / "wqb_read.cpp"),
                    core_ranges=_crs([geo.q_cores[i] for i in idx]),
                    compile_time_args=[geo.C, geo.Nq_t, tile, stride, geo.Kt, rows_per_barrier]
                    + [runs_mode, run_tiles, geo.banks]
                    + _ta(w),
                    common_runtime_args=[w.buffer_address(), land.buffer_address()],
                    runtime_args=rt,
                    config=ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc),
                )
            )
    program = ttnn.ProgramDescriptor()
    program.kernels = kernels
    program.semaphores = []
    program.cbs = []
    rows, cols = tuple(mesh.shape)
    desc = ttnn.MeshProgramDescriptor()
    desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(rows - 1, cols - 1))] = program
    return plan, desc


def probe(mesh, w, banks):
    """Per chip: NoC0 / NoC1 (x, y) of banks 0..banks-1 as seen from core (0, 1), and that core's own (x, y)."""
    core = ttnn.CoreCoord(0, 1)
    l1 = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(_crs([core]), [2, 64], ttnn.ShardOrientation.ROW_MAJOR),
    )
    out = ttnn.from_torch(
        torch.zeros((2, 64), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=l1,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    kernels = []
    for slot, (risc, noc) in enumerate(
        ((ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0), (ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1))
    ):
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(K / "probe_banks.cpp"),
                core_ranges=_crs([core]),
                compile_time_args=[banks, slot] + _ta(w),
                common_runtime_args=[w.buffer_address(), out.buffer_address()],
                runtime_args=ttnn.RuntimeArgs(),
                config=ttnn.DataMovementConfigDescriptor(processor=risc, noc=noc),
            )
        )
    program = ttnn.ProgramDescriptor()
    program.kernels = kernels
    program.semaphores = []
    program.cbs = []
    rows, cols = tuple(mesh.shape)
    desc = ttnn.MeshProgramDescriptor()
    desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(rows - 1, cols - 1))] = program
    ttnn.generic_op([w, out], desc)
    ttnn.synchronize_device(mesh)
    res = []
    for t in ttnn.get_device_tensors(out):
        v = ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF
        chip = {}
        for s in range(2):
            row = v[s].tolist()
            chip[f"noc{row[banks]}"] = dict(
                banks=[((h >> 4) & 0x3F, (h >> 10) & 0x3F) for h in row[:banks]], me=(row[banks + 1], row[banks + 2])
            )
        res.append(chip)
    return res

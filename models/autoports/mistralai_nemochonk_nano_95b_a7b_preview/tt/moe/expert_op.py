"""Standalone program around the routed-expert decode stage (kernels/expert_stage.hpp), for tests and timing until the
fused framework hosts the stage: one ttnn.generic_op, 32 worker cores (4 per DRAM bank, core (b, j) owns chip-local
hidden tile 4b+j), reads route record + latent x from DRAM, writes per-core fp32 partials [32, 768]."""
from __future__ import annotations

from pathlib import Path

import torch

import ttnn

from ..fused.program import crs as merged_crs  # few rectangles: launch cost scales with range count

from . import layout as L

KDIR = Path(__file__).resolve().parent / "kernels"
CB_X, CB_W, CB_ROUTE, CB_A, CB_Y, CB_TS = 0, 1, 2, 3, 4, 5


def worker_cores(mesh, noc=ttnn.NOC.NOC_0, per_bank=4):
    """per_bank cores per DRAM bank: the bank's optimal worker core and its nearest free neighbours.
    Returns list indexed [bank][j] of CoreCoord."""
    d = mesh.get_devices()[0] if hasattr(mesh, "get_devices") else mesh
    opt = d.get_optimal_dram_bank_to_logical_worker_assignment(noc)
    g = mesh.compute_with_storage_grid_size()
    used = {(c.x, c.y) for c in opt}
    out = []
    for c in opt:
        mine = [(c.x, c.y)]
        cand = sorted(
            ((x, y) for x in range(g.x) for y in range(g.y) if (x, y) not in used),
            key=lambda p: (abs(p[0] - c.x) + abs(p[1] - c.y), abs(p[1] - c.y), p),
        )
        for p in cand[: per_bank - 1]:
            mine.append(p)
            used.add(p)
        out.append([ttnn.CoreCoord(x, y) for x, y in mine])
    return out


def build_program(w, route, x, out, cores, fmt="bfp8", ne=10, noc=ttnn.NOC.NOC_0, nbuf=3, pattern_b=False, act_round=False):
    """cores[b] lists the bank's workers; with W workers per bank each owns U = 4 / W consecutive hidden tiles."""
    """w: weight tensor (uint32 rows, layout.py), route: uint32 [1, 32] DRAM, x: bf16 [1, 768] ROW_MAJOR DRAM,
    out: fp32 [64, 768] ROW_MAJOR DRAM (rows 32.. = per-worker wall-clock ticks). cores: worker_cores() output."""
    tb = L.tile_bytes(fmt)
    wdt = ttnn.bfloat8_b if fmt == "bfp8" else ttnn.bfloat4_b
    U = L.UNITS_PER_BANK // len(cores[0])
    flat = [(b, j, c) for b, row in enumerate(cores) for j, c in enumerate(row)]
    crs = merged_crs([c for _, _, c in flat])
    t1x32 = ttnn.TileDescriptor(ttnn.Tile([1, 32]))
    t32 = ttnn.TileDescriptor(ttnn.Tile([32, 32]))

    def cb(idx, fmt_dt, page, n, tile):
        return ttnn.CBDescriptor(
            total_size=page * n,
            core_ranges=crs,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt_dt, page_size=page, tile=tile)],
        )

    cb_w_tiles = max(nbuf, 2) * U * L.UNIT_TILES
    cbs = [
        cb(CB_X, ttnn.bfloat16, 64, L.K_TILES, t1x32),
        cb(CB_W, wdt, tb, cb_w_tiles, t32),
        ttnn.CBDescriptor(total_size=128, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_ROUTE, data_format=ttnn.uint32, page_size=128)]),
        cb(CB_A, ttnn.bfloat16, 64, 2 * U, t1x32),
        cb(CB_Y, ttnn.float32, 128, L.K_TILES, t1x32),
        ttnn.CBDescriptor(total_size=64, core_ranges=crs, format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=CB_TS, data_format=ttnn.uint32, page_size=64)]),
    ]
    pkt_tiles = 12 if fmt == "bfp8" else 24
    reader_ct = [CB_X, CB_W, CB_ROUTE, tb, pkt_tiles, cb_w_tiles, ne, U, CB_TS]
    writer_ct = [CB_Y, CB_TS]
    compute_ct = [CB_X, CB_W, CB_ROUTE, CB_A, CB_Y, ne, U]
    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for i, (b, j, c) in enumerate(flat):
        rr[c.x][c.y] = [b, w.buffer_address(), j * U * L.unit_bytes(fmt), L.expert_stride(fmt),
                        route.buffer_address(), x.buffer_address(), b + 8 * j]
        wr[c.x][c.y] = [out.buffer_address(), i]  # worker i = b * W + j owns hidden tiles 4b + jU .. + U-1
        cr[c.x][c.y] = []
    reader_cfg = ttnn.ReaderConfigDescriptor() if noc == ttnn.NOC.NOC_1 else ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0)
    writer_cfg = ttnn.DataMovementConfigDescriptor(
        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1 if noc == ttnn.NOC.NOC_0 else ttnn.NOC.NOC_0)
    kernels = [
        ttnn.KernelDescriptor(kernel_source=str(KDIR / ("test_expert_reader_b.cpp" if pattern_b else "test_expert_reader.cpp")), core_ranges=crs,
                              compile_time_args=reader_ct, runtime_args=rr, config=reader_cfg),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_expert_writer.cpp"), core_ranges=crs,
                              compile_time_args=writer_ct, runtime_args=wr, config=writer_cfg),
        ttnn.KernelDescriptor(kernel_source=str(KDIR / "test_expert_compute.cpp"), core_ranges=crs,
                              compile_time_args=compute_ct, runtime_args=cr,
                              defines=[("NEMO_MOE_ACT_RND", "1")] if act_round else [],
                              config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.LoFi,
                                                                  fp32_dest_acc_en=True)),
    ]
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def golden_core_partials(w1s, w2s, wts, x, chip):
    """fp32 reference of the per-hidden-tile partials [32, 768] on one chip. w1s/w2s: dequantized [4096,768]/[768,4096]."""
    out = torch.zeros(L.H_TILES, L.LATENT, dtype=torch.float64)
    xd = x.double().reshape(-1)
    for w1, w2, wt in zip(w1s, w2s, wts):
        sl = slice(chip * L.HID_CHIP, (chip + 1) * L.HID_CHIP)
        h = w1[sl].double() @ xd
        a = torch.relu(16 * torch.tanh(h / 16)) ** 2 * float(wt)
        part = (w2[:, sl].double() * a[None, :])  # [768, 1024]
        out += part.reshape(L.LATENT, L.H_TILES, 32).sum(-1).T
    return out.float()

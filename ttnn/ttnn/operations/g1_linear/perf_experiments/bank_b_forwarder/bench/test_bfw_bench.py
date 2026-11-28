# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""bank_b_forwarder stage 1: the R1b-bank B-delivery stage of g1_linear in isolation.

The op's real bank layout (pd.plan + pd.bank_layout on the real A / B tensors: members, columns, bank homes), the
real B (bfp4_b, DRAM interleaved), the op's B ring (depth 3 x block_k x block_n), its K deliveries (num_k_blocks - 1
whole K-blocks + the last cut in `tail` pieces); compute replaced by a fixed hold per delivery (DELAY us per 32 K
rows) on BRISC (which also checksums the delivered bytes). A rounds / output writes are not modeled.

Variants:  direct            the op's reader (one read per K row of the member's bank run, barrier per delivery)
           pull_R{r}_S{s}_A{a}  one forwarder per bank streams R-row chunks (a in flight, s staging slots),
                             members pull their slices from its L1
           push_R{r}_S{s}_A{a}  the forwarder writes every member's slices into their ring slots

Run: scripts/run_safe_pytest.sh <this file> -s [-k <shape>]    (device wall clock, no profiler needed)
Prints per bank: member B-end min / max, bank end; whole-stage finish; checksum agreement with `direct`."""

import math
import os

import pytest
import ttnn

from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

KDIR = os.path.join(os.path.dirname(__file__), "kernels")
CLK = 1350.0  # cycles per us
DELAY_US = float(os.environ.get("BFW_DELAY_US", "4.7"))
DEPTH = 3
STRIDE = int(os.environ.get("BFW_STRIDE", "64"))  # checksum: one word per STRIDE words (inside the hold)


def _setup(device, m, k, n, a_l1, wdt):
    import torch  # local: no global torch import under ttnn/

    torch.manual_seed(0)
    a = ttnn.from_torch(
        torch.randn(1, m, k),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG if a_l1 else ttnn.DRAM_MEMORY_CONFIG,
    )
    b = ttnn.from_torch(torch.randn(k, n) / math.sqrt(k), dtype=wdt, layout=ttnn.TILE_LAYOUT, device=device)
    probe = ttnn.allocate_tensor_on_device(ttnn.Shape([1, m, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
    geom, grid, blk, (gx, gy) = pd.plan(a, b, probe, True, device, math_fidelity=ttnn.MathFidelity.LoFi)
    ttnn.deallocate(probe)
    ttnn.deallocate(a)
    assert grid.placement == "bank", grid
    rows = grid.grid_n // gx
    lay = pd.bank_layout(geom, gx, rows, fill=pd.bank_fill(geom, grid))
    tail = pd.bank_k_tail(geom, grid, blk, 2)
    return b, geom, blk, lay, gx, rows, tail


def _virt(device, x, y):
    v = device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))
    return v.x, v.y


def _forwarders(geom, lay, gx, rows):
    """bank u -> the member at the bank's optimal NoC0 reader (its home), else the response-nearest member."""
    fw = {}
    for u in range(geom.b_banks):
        mem = [xy for xy, (uu, _, w) in lay.items() if uu == u and w > 0]
        hx, hy = geom.bank_home[u]
        fw[u] = min(mem, key=lambda c: ((c[0] - hx) % gx + (c[1] - hy) % rows, c))
    return fw


def _run(device, b, geom, blk, lay, gx, rows, tail, mode, R=2, S=6, AH=3, ANN=1):
    import torch  # local: no global torch import under ttnn/

    tile_bytes = geom.b_tile_bytes
    nt = geom.tensor_n_tiles
    banks = geom.b_banks
    assert nt % banks == 0
    bank_row_tiles = nt // banks
    n_rows = geom.tensor_k_tiles
    bk, bn = blk.block_k_tiles, blk.block_n_tiles
    n_full = blk.num_k_blocks - 1  # the last K-block is delivered in `tail` equal pieces
    tail_eff = max(tail, 1)
    chunk_bytes = R * bank_row_tiles * tile_bytes
    allc = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, rows - 1))])
    slot_tiles = bk * bn
    n_sem = 1 + max(S, DEPTH)
    cbs = [
        ttnn.CBDescriptor(
            total_size=DEPTH * slot_tiles * tile_bytes,
            core_ranges=allc,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=b.dtype, page_size=tile_bytes)],
        ),
        ttnn.CBDescriptor(
            total_size=S * chunk_bytes if mode in (1, 2) else 1024,
            core_ranges=allc,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=1, data_format=ttnn.bfloat16, page_size=chunk_bytes if mode in (1, 2) else 1024
                )
            ],
        ),
        ttnn.CBDescriptor(
            total_size=128,
            core_ranges=allc,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=128)],
        ),
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=allc, initial_value=0) for i in range(n_sem)]
    out = ttnn.from_torch(
        torch.zeros(128, 32, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    fw = _forwarders(geom, lay, gx, rows)
    rd_rt, cs_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for (x, y), (u, t0, w) in lay.items():
        role = 0 if w == 0 else (2 if mode and fw[u] == (x, y) else 1)
        fx, fy = _virt(device, *fw[u]) if w else (0, 0)
        others = []
        if role == 2 or (mode == 3 and w):
            for (mx, my), (uu, mt0, mw) in sorted(lay.items()):
                if uu == u and mw > 0 and (mx, my) != (x, y):
                    others += [*_virt(device, mx, my), mt0, mw]
        n_members = len(others) // 4 + 1
        rd_rt[x][y] = [b.buffer_address(), role, u + banks * t0, t0, w, u, fx, fy, n_members] + others
        cs_rt[x][y] = [out.buffer_address(), y * gx + x, role, w, fx, fy]
    rd_ct = [mode, R, S, AH, bn, tile_bytes, bank_row_tiles, n_rows, bk, n_full, tail_eff, 0, 1, nt, DEPTH, ANN]
    rd_ct += list(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    cs_ct = [mode, bn, tile_bytes, n_rows, bk, n_full, tail_eff, int(DELAY_US * CLK), STRIDE, 1, DEPTH]
    cs_ct += list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "bfw_reader.cpp"),
            core_ranges=allc,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
        ),
        ttnn.KernelDescriptor(
            kernel_source=os.path.join(KDIR, "bfw_consumer.cpp"),
            core_ranges=allc,
            compile_time_args=cs_ct,
            runtime_args=cs_rt,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
        ),
    ]
    ttnn.generic_op([b, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs))
    res = (ttnn.to_torch(out).to(torch.int64) & 0xFFFFFFFF).tolist()
    ttnn.deallocate(out)
    return res, fw


def _report(name, res, lay, gx, fw, banks):
    work = {xy: v for xy, v in lay.items() if v[2] > 0}
    rec = {xy: res[xy[1] * gx + xy[0]] for xy in work}
    t0 = min(r[0] for r in rec.values())
    us = lambda c: ((c - t0) & 0xFFFFFFFF) / CLK
    lines, bank_ends, spreads = [], [], []
    for u in range(banks):
        mem = [xy for xy in work if work[xy][0] == u]
        ends = [us(rec[xy][2]) for xy in mem]
        bank_end = max(ends)
        fwd = rec[fw[u]][3] if rec[fw[u]][31] == 2 and name.startswith(("pull", "push")) else 0
        gate = max(rec[xy][6] for xy in mem) / CLK if name.startswith("lock") else None
        bank_ends.append(bank_end)
        spreads.append((min(ends), max(ends)))
        lines.append(
            f"  bank {u}: {len(mem):2d} members  B-end {min(ends):5.1f} .. {max(ends):5.1f} us"
            + (
                f"  (fwd last chunk {us(fwd):5.1f}; stalls land {rec[fw[u]][5] / CLK:4.1f} cons {rec[fw[u]][6] / CLK:4.1f}"
                f" self {rec[fw[u]][7] / CLK:4.1f})"
                if fwd
                else ""
            )
            + (f"  (max gate stall {gate:4.1f})" if gate is not None else "")
            + f"  first data {min(us(rec[xy][8]) for xy in mem):5.1f}..{max(us(rec[xy][8]) for xy in mem):5.1f}"
            + f"  done {min(us(rec[xy][29]) for xy in mem):5.1f}..{max(us(rec[xy][29]) for xy in mem):5.1f}"
        )
    if os.environ.get("BFW_DETAIL"):
        for u in [int(v) for v in os.environ["BFW_DETAIL"].split("/")]:
            mem = sorted((xy for xy in work if work[xy][0] == u), key=lambda xy: rec[xy][2])
            lines.append(
                f"    bank {u} members (x,y:w B-end): "
                + " ".join(f"{x},{y}:{work[(x, y)][2]} {us(rec[(x, y)][2]):.1f}" for x, y in mem)
            )
    done = max(us(r[29]) for r in rec.values())
    print(
        f"\nBFW {name}: finish {done:5.1f} us  bank end {min(bank_ends):5.1f}..{max(bank_ends):5.1f}  "
        f"member B-end {min(s[0] for s in spreads):5.1f}..{max(s[1] for s in spreads):5.1f}"
    )
    print("\n".join(lines))
    return {xy: r[30] for xy, r in rec.items()}, done


SHAPES = {
    "gate_up_l1": (128, 5120, 8704, True, ttnn.bfloat4_b),  # PERF FOCUS 1
    "m64_gate_up": (64, 5120, 8704, False, ttnn.bfloat4_b),
    "m256_gate_up": (256, 5120, 8704, False, ttnn.bfloat4_b),
}
VARIANTS = os.environ.get("BFW_VARIANTS", "direct,pull_2_6_3,push_2_6_3,direct").split(",")


@pytest.mark.parametrize("shape", list(SHAPES))
def test_bfw(device, shape):
    b, geom, blk, lay, gx, rows, tail = _setup(device, *SHAPES[shape])
    print(f"\nSHAPE {shape}: blk {blk}  tail {tail}")
    sums = {}
    for v in VARIANTS:
        parts = v.split("_")
        mode = {"direct": 0, "pull": 1, "push": 2, "lock": 3}[parts[0]]
        kw = (
            dict(R=int(parts[1]), S=int(parts[2]), AH=int(parts[3]), ANN=int(parts[4]) if len(parts) > 4 else 1)
            if mode
            else {}
        )
        res, fw = _run(device, b, geom, blk, lay, gx, rows, tail, mode, **kw)
        s, _ = _report(v, res, lay, gx, fw, geom.b_banks)
        sums[v] = s
    ref = sums[VARIANTS[0]]
    for v, s in sums.items():
        bad = [xy for xy in ref if s[xy] != ref[xy]]
        print(f"CHECK {v}: {'OK' if not bad else f'MISMATCH on {len(bad)} cores {bad[:4]}'}")
    for v, s in sums.items():
        assert all(s[xy] == ref[xy] for xy in ref), v

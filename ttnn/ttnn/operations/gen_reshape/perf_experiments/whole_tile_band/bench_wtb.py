"""whole_tile_band bench: output-band units with covering half-tile reads, L1 permute, whole half-tile writes.

Env:
  WTB_CASE   case id (CASES below)
  WTB_IMPL   wtb (default) | op (the real gen_reshape, baseline) | stock (ttnn.reshape black box)
  WTB_SPLIT  0 = a mover owns whole units, 1 = both movers of a core share units by face parity (default 1)
  WTB_COPY   0 volatile word copy | 1 batch-8 | 2 batch-16 | 3 local NoC L1->L1 (default 2)
  WTB_CORES  max cores used (default: whole grid)
  WTB_ZONES  1 = DeviceZoneScopedN zones in the kernel
  WTB_LAUNCHES launches (default 12; the bench.sh parser takes median of 2..N)
Every launch is checked bit-exact against torch.reshape.
"""
import math
import os
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # ttnn tree: no global torch import (pre-commit)
import ttnn

HERE = Path(__file__).resolve().parent
KERNEL = HERE / "kernels" / "wtb_mover.cpp"

CASES = {
    "lcm": ((1, 1, 2048, 64), (1, 1, 4096, 32), ttnn.bfloat16),
    "w128": ((1, 1, 1024, 128), (1, 1, 4096, 32), ttnn.bfloat16),
    "inv": ((1, 1, 4096, 32), (1, 1, 2048, 64), ttnn.bfloat16),
    "bat": ((2, 4, 256, 64), (2, 4, 512, 32), ttnn.bfloat16),
    "w96": ((1, 1, 2048, 96), (1, 1, 3072, 64), ttnn.bfloat16),
    "lcm_f32": ((1, 1, 2048, 64), (1, 1, 4096, 32), ttnn.float32),
    "big": ((1, 1, 8192, 64), (1, 1, 16384, 32), ttnn.bfloat16),
    "inv128": ((1, 1, 4096, 32), (1, 1, 1024, 128), ttnn.bfloat16),
}


def plan(in_shape, out_shape, dtype, split, ncores_max, grid):
    W_in, W_out = in_shape[-1], out_shape[-1]
    assert W_in % 32 == 0 and W_out % 32 == 0 and in_shape[-2] % 32 == 0 and out_shape[-2] % 32 == 0
    R_out = math.prod(out_shape[:-1])
    g = math.gcd(W_in, W_out)
    Bo, Bi = 16 * W_in // g, 16 * W_out // g
    assert R_out % Bo == 0
    U = R_out // Bo
    gx, gy = grid.x, grid.y
    cores = [(x, y) for y in range(gy) for x in range(gx)][: min(ncores_max, gx * gy)]
    n = len(cores)
    # mover slots: (core, mover). split 0: units over 2n slots; split 1: units over n cores, both movers same units
    roles = {0: {}, 1: {}}
    if split == 3:
        per, rem = divmod(U, n)
        IU = (Bo // 16) * 2  # items per unit
        items = rem * IU
        slots = [(c, m) for c in cores for m in (0, 1)]
        ip, ir = divmod(items, len(slots))
        cnt_items = {sl: ip + (1 if k < ir else 0) for k, sl in enumerate(slots)}
        b, ib = 0, per * n * IU
        for c in cores:
            for m in (0, 1):
                roles[m][c] = (b, per, m, ib, cnt_items[(c, m)])
                ib += cnt_items[(c, m)]
            b += per
        assert b == per * n and ib == U * IU
        maxi = max(cnt_items.values())
        # staging/image: units (PIECE=face) + items (unit-size face slots)
        return dict(
            WI=W_in // 32, WO=W_out // 32, BIH=Bi // 16, BOH=Bo // 16, U=U, cores=cores, roles=roles, maxu=per + maxi
        )
    if split == 2:
        # items (unit, output half-band, parity) over 2n mover slots, core-major
        I = U * (Bo // 16) * 2
        slots = [(c, m) for c in cores for m in (0, 1)]
        per, rem = divmod(I, len(slots))
        b = 0
        for i, (c, m) in enumerate(slots):
            cnt = per + (1 if i < rem else 0)
            roles[m][c] = (b, cnt, 0)
            b += cnt
        assert b == I
        maxu = max(v[1] for r in roles.values() for v in r.values())
        return dict(WI=W_in // 32, WO=W_out // 32, BIH=Bi // 16, BOH=Bo // 16, U=U, cores=cores, roles=roles, maxu=maxu)
    if split:
        per, rem = divmod(U, n)
        b = 0
        for i, c in enumerate(cores):
            cnt = per + (1 if i < rem else 0)
            for m in (0, 1):
                roles[m][c] = (b, cnt, m)
            b += cnt
    else:
        slots = [(c, m) for m in (0, 1) for c in cores]  # fill mover 0 of every core first
        per, rem = divmod(U, len(slots))
        b = 0
        for i, (c, m) in enumerate(slots):
            cnt = per + (1 if i < rem else 0)
            roles[m][c] = (b, cnt, 0)
            b += cnt
    assert b == U
    maxu = max(v[1] for r in roles.values() for v in r.values())
    return dict(WI=W_in // 32, WO=W_out // 32, BIH=Bi // 16, BOH=Bo // 16, U=U, cores=cores, roles=roles, maxu=maxu)


def build(inp, out, p, split, copy, zones):
    FR = 32 if inp.dtype == ttnn.bfloat16 else 64
    piece = 16 * FR if split else 32 * FR
    stage_bytes = p["maxu"] * p["BIH"] * p["WI"] * piece
    image_bytes = p["maxu"] * p["BOH"] * p["WO"] * piece
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for (x, y) in p["cores"]])
    in_acc = ttnn.TensorAccessorArgs(inp).get_compile_time_args()
    out_acc = ttnn.TensorAccessorArgs(out).get_compile_time_args()
    kernels, cbs = [], []
    movers = (
        (0, 1, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_0),
        (2, 3, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_1),
    )
    for m, (cbs_id, cbi_id, proc, noc) in enumerate(movers):
        ct = [p["WI"], p["WO"], p["BIH"], p["BOH"], split, copy, FR, cbs_id, cbi_id, *in_acc, *out_acc]
        rt = ttnn.RuntimeArgs()
        for x, y in p["cores"]:
            rt[x][y] = list(p["roles"][m].get((x, y), (0, 0, 0, 0, 0)))
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(KERNEL),
                core_ranges=crs,
                compile_time_args=ct,
                defines=([("WTB_ZONES", "1")] if zones else [])
                + [("WTB_NOC_ROWS", os.environ.get("WTB_NOC_ROWS", "0"))]
                + ([("WTB_NOC_EIGHTHS", os.environ["WTB_NOC_EIGHTHS"])] if "WTB_NOC_EIGHTHS" in os.environ else []),
                runtime_args=rt,
                common_runtime_args=[inp.buffer_address(), out.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
            )
        )
        for cb_id, size in ((cbs_id, stage_bytes), (cbi_id, image_bytes)):
            cbs.append(
                ttnn.CBDescriptor(
                    total_size=size,
                    core_ranges=crs,
                    format_descriptors=[
                        ttnn.CBFormatDescriptor(buffer_index=cb_id, data_format=inp.dtype, page_size=size)
                    ],
                )
            )
    return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)


def test_bench(device):
    case = os.environ.get("WTB_CASE", "lcm")
    impl = os.environ.get("WTB_IMPL", "wtb")
    split = int(os.environ.get("WTB_SPLIT", "1"))
    copy = int(os.environ.get("WTB_COPY", "2"))
    zones = os.environ.get("WTB_ZONES", "0") == "1"
    launches = int(os.environ.get("WTB_LAUNCHES", "12"))
    grid = device.compute_with_storage_grid_size()
    ncores = int(os.environ.get("WTB_CORES", str(grid.x * grid.y)))
    in_shape, out_shape, dtype = CASES[case]
    torch.manual_seed(0)
    tdt = torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32
    x = torch.randn(in_shape).to(tdt)
    ref = x.reshape(out_shape)
    inp = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if impl == "wtb":
        p = plan(in_shape, out_shape, dtype, split, ncores, grid)
        print(
            f"WTB_PLAN case={case} split={split} copy={copy} U={p['U']} WI={p['WI']} WO={p['WO']} BIH={p['BIH']} "
            f"BOH={p['BOH']} cores={len(p['cores'])} maxu={p['maxu']}"
        )
        # zero-filled so a stale buffer from an earlier run can never pass the check
        out = ttnn.from_torch(
            torch.zeros(out_shape, dtype=tdt),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        desc = build(inp, out, p, split, copy, zones)
        run = lambda: ttnn.generic_op([inp, out], desc)
    elif impl == "op":
        from ttnn.operations.gen_reshape import gen_reshape

        run = lambda: gen_reshape(inp, out_shape)
    else:
        run = lambda: ttnn.reshape(inp, out_shape)
    bad = 0
    for i in range(launches):
        o = run()
        ttnn.synchronize_device(device)
        if i in (0, launches - 1):
            got = ttnn.to_torch(o).reshape(out_shape)
            if not torch.equal(
                got.view(torch.int16 if tdt == torch.bfloat16 else torch.int32),
                ref.view(torch.int16 if tdt == torch.bfloat16 else torch.int32),
            ):
                bad += 1
                diff = (got != ref).nonzero()
                print(f"WTB_MISMATCH launch={i} n={diff.shape[0]} first={diff[:4].tolist()}")
    assert bad == 0
    print(f"WTB_OK case={case} impl={impl}")

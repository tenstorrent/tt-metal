# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""LAB E7: the fused shared-expert RMS norm (e7_shared_norm.shared_rms_norm) vs torch, and its device time.

Functional:  scripts/run_safe_pytest_fanout.sh --chip 2 models/demos/moe_block/lab_ergo/test_e7_shared_norm.py
Timed:       scripts/run_safe_pytest_fanout.sh --chip 2 --profile \
                 "models/demos/moe_block/lab_ergo/test_e7_shared_norm.py::test_e7_time[320-auto]"
             python models/demos/moe_block/lab_ergo/e6_parse.py <ops csv>   (1 warm-up + E7_TIMED calls)
Env: E7_TIMED (default 8), E7_FID (hifi4 | hifi2 | lofi).
"""
import os

import pytest
import torch
import ttnn

from models.common.utility_functions import comp_pcc
from models.demos.moe_block.lab_ergo import e7_shared_norm as e7

H = 8192
LAYOUTS = {"auto": {}, "w11h1": dict(gw=11, gh=1), "w11h2": dict(gw=11, gh=2), "w5h1": dict(gw=5, gh=1)}


def _fid():
    return {
        "hifi4": ttnn.MathFidelity.HiFi4,
        "hifi2": ttnn.MathFidelity.HiFi2,
        "lofi": ttnn.MathFidelity.LoFi,
    }[os.environ.get("E7_FID", "hifi4")]


def _kw(layout):
    kw = dict(LAYOUTS[layout], fidelity=_fid())
    for k in ("xb", "wb", "rnoc", "v0", "split", "xch", "pipe", "dm2", "rsplit"):
        if os.environ.get("E7_" + k.upper()):
            kw[k] = int(os.environ["E7_" + k.upper()])
    return kw


def _data(R, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, R, H, generator=gen) * (0.2 + 3 * torch.rand(1, 1, R, 1, generator=gen))
    g = 1 + 0.5 * torch.randn(H, generator=gen)
    return x, g


def _ref(x, g, eps=1e-6):
    x = x.double()
    return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g.double()).float()


def _dev(device, x, g):
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    tg = ttnn.from_torch(g.reshape(1, 1, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return tx, tg


def _check(tag, x, g, y):
    # reference from the bf16-rounded inputs the device saw
    ref = _ref(x.bfloat16().float(), g.bfloat16().float())
    out = ttnn.to_torch(y).float()
    if os.environ.get("E7_DBG"):
        o = out.reshape(-1, 32, H // 32, 32)
        bad = (~torch.isfinite(o)).any(-1).any(1)  # [Rt, Ht]
        rr = (out / ref).reshape(-1, 32, H // 32, 32)
        print("nonfinite per row tile:", bad.sum(-1).tolist())
        print("median ratio per row tile:", [f"{rr[i][torch.isfinite(rr[i])].median().item():.3f}" if torch.isfinite(rr[i]).any() else "-" for i in range(rr.shape[0])])
    ok, pcc = comp_pcc(ref, out, 0.9999)
    err = (out - ref).abs()
    rel = err.max().item() / ref.abs().max().item()
    # per-row scale error: least squares of out against ref per row
    scale = (out * ref).sum(-1) / (ref * ref).sum(-1)
    print(f"E7 {tag}: pcc {pcc:.7f} max abs err {err.max().item():.4g} (max |ref| {ref.abs().max().item():.3g}, "
          f"rel {rel:.3g}) row scale err mean {(scale - 1).mean().item():+.2e} max {(scale - 1).abs().max().item():.2e}")
    return ok


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("R", [160, 320, 640])
def test_e7_correct(device, R, layout):
    kw = _kw(layout)
    groups = e7.plan(R // 32, (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y),
                     kw.get("gw"), kw.get("gh"))
    print(f"E7 plan R {R} {layout}: {len(groups)} groups x C {len(groups[0][0])}, rows/group "
          f"{sorted(set(gr[3] for gr in groups))}")
    oks = []
    for seed in (1, 2):  # the second call is a program cache hit with new tensors (new addresses)
        x, g = _data(R, seed)
        tx, tg = _dev(device, x, g)
        y = e7.shared_rms_norm(tx, tg, **kw)
        oks.append(_check(f"R {R} {layout} seed {seed}", x, g, y))
    assert all(oks)


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("R", [160, 320, 640])
def test_e7_time(device, R, layout):
    kw = _kw(layout)
    x, g = _data(R, 1)
    tx, tg = _dev(device, x, g)
    n = int(os.environ.get("E7_TIMED", "8"))
    y = None
    for _ in range(1 + n):
        if y is not None:
            ttnn.deallocate(y)
        y = e7.shared_rms_norm(tx, tg, **kw)
        ttnn.synchronize_device(device)
    assert _check(f"timed R {R} {layout}", x, g, y)


def test_e7_mesh_coords(device):
    """Print the virtual NoC coordinates of the grid (the multicast rectangles must be contiguous)."""
    grid = device.compute_with_storage_grid_size()
    xs = [device.worker_core_from_logical_core(ttnn.CoreCoord(i, 0)).x for i in range(grid.x)]
    ys = [device.worker_core_from_logical_core(ttnn.CoreCoord(0, j)).y for j in range(grid.y)]
    print(f"E7 grid {grid.x}x{grid.y} virtual x {xs} y {ys} device type {type(device).__name__}")


@pytest.mark.parametrize("R", [640])
def test_e7_dbg_xg(device, R):
    """dbg 1: the output is x * g (no scale): checks the x reads and the g multiply alone."""
    x, g = _data(R, 1)
    tx, tg = _dev(device, x, g)
    y = e7.shared_rms_norm(tx, tg, dbg=1)
    out = ttnn.to_torch(y).float()
    ref = x.bfloat16().float() * g.bfloat16().float()
    rr = ((out - ref).abs() > 0.02 * ref.abs() + 1e-3).reshape(-1, 32, H // 32, 32).any(-1).any(1)
    print("E7 dbg bad tiles per row tile:", rr.sum(-1).tolist())
    print("E7 dbg row tile 1 bad cols:", "".join("x" if b else "." for b in rr[1].tolist()))


def test_e7_probe_banks(device):
    """Where the DRAM pages' NoC endpoints are (x, y on NOC 0 / NOC 1), seen from logical cores (0,0) and (10,0)."""
    x = ttnn.from_torch(torch.zeros(1, 1, 32, 32 * 16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for cx in (0, 10):
        y = ttnn.from_torch(torch.zeros(1, 1, 32, 32, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT,
                            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, 0), ttnn.CoreCoord(cx, 0))])
        rt = ttnn.RuntimeArgs()
        rt[cx][0] = [x.buffer_address(), y.buffer_address()]
        k = ttnn.KernelDescriptor(
            kernel_source=e7.KDIR + "e7_probe.cpp", source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core,
            compile_time_args=[0] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(y).get_compile_time_args()),
            runtime_args=rt, config=ttnn.WriterConfigDescriptor())
        cb = ttnn.CBDescriptor(total_size=4096, core_ranges=core,
                               format_descriptors=[ttnn.CBFormatDescriptor(0, ttnn.uint32, 4096)])
        ttnn.generic_op([x, y], ttnn.ProgramDescriptor(kernels=[k], cbs=[cb], semaphores=[]))
        w = ttnn.to_torch(y).flatten()
        # to_torch untilizes: words are in face order; re-read the raw first 68 words row-major from face 0
        raw = ttnn.to_torch(y).reshape(32, 32)
        faces = torch.cat([raw[:16, :16].flatten(), raw[:16, 16:].flatten()])
        print(f"E7 probe core ({cx},0): pages (x0,y0,x1,y1):", [tuple(faces[4 * i:4 * i + 4].tolist()) for i in range(16)],
              "my (x0,y0,x1,y1):", faces[64:68].tolist())


@pytest.mark.parametrize("R", [160, 320, 640])
def test_e7_inplace(device, R):
    """y = x (in place): every core reads all of its x tiles before it writes any y tile."""
    x, g = _data(R, 3)
    tx, tg = _dev(device, x, g)
    y = e7.shared_rms_norm(tx, tg, y=tx, **_kw("auto"))
    assert _check(f"in place R {R}", x, g, y)


@pytest.mark.parametrize("device_params", [{"trace_region_size": 200000}], indirect=True)
@pytest.mark.parametrize("R", [160, 320])
def test_e7_trace(device, R):
    """Captured once in a trace, replayed with new x copied into the same input tensor; y persistent."""
    x0, g = _data(R, 4)
    tx, tg = _dev(device, x0, g)
    ty = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, R, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                        ttnn.DRAM_MEMORY_CONFIG)
    e7.shared_rms_norm(tx, tg, y=ty, **_kw("auto"))  # compile / cache
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    e7.shared_rms_norm(tx, tg, y=ty, **_kw("auto"))
    ttnn.end_trace_capture(device, tid, cq_id=0)
    oks = []
    for seed in (5, 6, 7):
        x, _ = _data(R, seed)
        hx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(hx, tx)
        ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
        oks.append(_check(f"trace R {R} seed {seed}", x, g, ty))
    ttnn.release_trace(device, tid)
    assert all(oks)


@pytest.mark.parametrize("op", ["clone", "mul_scalar", "typecast_noop"])
@pytest.mark.parametrize("R", [160, 320])
def test_e7_floor(device, R, op):
    """Practical DRAM floor: generic ttnn ops that read and write the same bytes (x -> y, [1,1,R,8192] bf16)."""
    x, _ = _data(R, 1)
    tx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for _ in range(1 + int(os.environ.get("E7_TIMED", "8"))):
        if op == "clone":
            y = ttnn.clone(tx, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        elif op == "mul_scalar":
            y = ttnn.multiply(tx, 1.5)
        else:
            y = ttnn.typecast(tx, ttnn.bfloat16)
        ttnn.synchronize_device(device)
        ttnn.deallocate(y)

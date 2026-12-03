# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""kwalk_unpack_balance micro-benchmark: the op's raw K-walk alone (compute kernel only, A / B resident in L1 on every
core, fp32 partials with packer L1 accumulation), mixing 1 x SBW row passes with SBHC x 1 column passes.

    scripts/run_safe_pytest.sh --run-all <this file> [-k <token>]       (or run.sh)

KWB_CELLS="name,name,..." picks the cells (names in CELLS). One launch per cell; DEVICE KERNEL DURATION [ns] from the
in-process device profiler. Correctness: PCC vs torch (fp64) and bit-identity vs the cell's `ref` (the op's row walk
on the same block). Diagnostic cells (DIAG != 0) are timed only.
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

from pathlib import Path

import pytest
import ttnn

torch = pytest.importorskip("torch")

HERE = Path(__file__).parent
CLOCK_GHZ = 1.35
CB_A, CB_B, CB_P, CB_S = 0, 1, 24, 2
NUM_CBS = 64
TILE = 32

FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}

# name -> params. bm/bn/bk block tiles, nkb K-blocks, rows_col rows walked by sbhc x 1 column passes, diag (0 real,
# bit0 unpack-only, bit1 math-only, bit2 no-pack), alt (odd K-blocks: columns first), noise (loopback NoC writes, B/cycle).
BASE = dict(
    bm=13,
    bn=12,
    bk=4,
    nkb=32,
    rows_col=0,
    diag=0,
    alt=1,
    sbw=4,
    sbhc=4,
    noise=0,
    fid="lofi",
    fp32=True,
    adt="bf16",
    bdt="bf16",
    ref=None,
)
CELLS = {
    # focus block 13 x 12, block_k 4, 32 K-blocks (Qwen-Image wo per core)
    "row": dict(),
    "row_unp": dict(diag=1),
    "row_math": dict(diag=2),
    "row_nopack": dict(diag=4),
    "row_unp_nopack": dict(diag=5),
    "row_math_nopack": dict(diag=6),
    "row_floor": dict(diag=3),
    "row_floor_nopack": dict(diag=7),
    "mix4": dict(rows_col=4, ref="row"),
    "mix8": dict(rows_col=8, ref="row"),
    "mix12": dict(rows_col=12, ref="row"),
    "mix8_noalt": dict(rows_col=8, alt=0, ref="row"),
    # 12 x 12: pure row vs pure column walk
    "row12": dict(bm=12),
    "col12": dict(bm=12, rows_col=12, ref="row12"),
    "col12_unp": dict(bm=12, rows_col=12, diag=1),
    "col12_math": dict(bm=12, rows_col=12, diag=2),
    "col12_nopack": dict(bm=12, rows_col=12, diag=4),
    "col12_unp_nopack": dict(bm=12, rows_col=12, diag=5),
    "row12_unp_nopack": dict(bm=12, diag=5),
    "row12_nopack": dict(bm=12, diag=4),
    "row12_unp": dict(bm=12, diag=1),
    # deeper K per pass (pack amortized): block_k 8
    "row_k8": dict(bk=8, nkb=16),
    "row_k8_unp": dict(bk=8, nkb=16, diag=1),
    "col12_k8_unp": dict(bm=12, bk=8, nkb=16, rows_col=12, diag=1),
    # diagnostic formats (NOT candidates: the op's dtypes are fixed): bytes-sensitivity of each unpacker
    "row_bfp8b_unp": dict(bdt="bfp8", diag=1),
    "row_bfp8b": dict(bdt="bfp8"),
    "col12_bfp8a_unp": dict(bm=12, rows_col=12, adt="bfp8", diag=1),
    "col12_bfp8a": dict(bm=12, rows_col=12, adt="bfp8"),
    # under concurrent NoC writes landing in L1 (~16 B/cycle, the op's per-core multicast payload rate)
    "row_noise": dict(noise=16),
    "mix8_noise": dict(rows_col=8, noise=16, ref="row_noise"),
    "row_unp_noise": dict(noise=16, diag=1),
    "row_math_noise": dict(noise=16, diag=2),
    "row_bfp8b_noise": dict(bdt="bfp8", noise=16),
    "row12_noise": dict(bm=12, noise=16),
    "col12_noise": dict(bm=12, rows_col=12, noise=16, ref="row12_noise"),
    "col12_unp_noise": dict(bm=12, rows_col=12, noise=16, diag=1),
    "row_noise64": dict(noise=64),
    "mix8_noise64": dict(rows_col=8, noise=64, ref="row_noise64"),
    # domain: HiFi2 (FLUX-like 6 x 10 block 2x2 is the op's choice; here the row/col family), 16-bit DEST
    "row_hifi2": dict(fid="hifi2", nkb=16),
    "mix8_hifi2": dict(rows_col=8, fid="hifi2", nkb=16, ref="row_hifi2"),
    "row_d16": dict(fp32=False, sbw=4),
    "mix8_d16": dict(rows_col=8, fp32=False, ref="row_d16"),
}
DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b}


def _grid(device):
    g = device.compute_with_storage_grid_size()
    n = int(os.environ.get("KWB_CORES", "110"))
    cores = []
    for y in range(g.y):
        for x in range(g.x):
            cores.append((x, y))
    cores = cores[:n]
    rs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    return rs, len(cores)


def _shard(rs, rows, cols):
    return ttnn.create_sharded_memory_config(
        shape=(rows, cols),
        core_grid=rs,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _run(device, p, seed=0):
    rs, nc = _grid(device)
    bm, bn, bk = p["bm"], p["bn"], p["bk"]
    torch.manual_seed(seed)
    a = torch.randn(nc, bm * TILE, bk * TILE).bfloat16().float()
    b = torch.randn(nc, bk * TILE, bn * TILE).bfloat16().float()
    ta = ttnn.from_torch(
        a.reshape(nc * bm * TILE, bk * TILE),
        dtype=DTYPES[p["adt"]],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_shard(rs, bm * TILE, bk * TILE),
    )
    tb = ttnn.from_torch(
        b.reshape(nc * bk * TILE, bn * TILE),
        dtype=DTYPES[p["bdt"]],
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=_shard(rs, bk * TILE, bn * TILE),
    )
    # the values the device actually multiplies (bfp8 rounding included)
    a_eff = ttnn.to_torch(ta).float().reshape(nc, bm * TILE, bk * TILE)
    b_eff = ttnn.to_torch(tb).float().reshape(nc, bk * TILE, bn * TILE)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([nc * bm * TILE, bn * TILE]),
        ttnn.float32,
        ttnn.TILE_LAYOUT,
        device,
        _shard(rs, bm * TILE, bn * TILE),
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_A, ta),
        ttnn.cb_descriptor_from_sharded_tensor(CB_B, tb),
        ttnn.cb_descriptor_from_sharded_tensor(CB_P, out),
    ]
    io = [ta, tb]
    kernels = []
    flag_addr = 0
    if p["noise"]:
        nt = 33
        scratch = ttnn.allocate_tensor_on_device(
            ttnn.Shape([nc * nt * TILE, TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, _shard(rs, nt * TILE, TILE)
        )
        io.append(scratch)
        flag_addr = scratch.buffer_address()
        chunk = 2048
        period = int(round(chunk / p["noise"]))
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=str(HERE / "kernels" / "kwb_noise.cpp"),
                core_ranges=rs,
                compile_time_args=[flag_addr, chunk, period, 16 * 2048],
                defines=[],
                runtime_args=[],
                config=ttnn.WriterConfigDescriptor(),
            )
        )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=FID[p["fid"]], fp32_dest_acc_en=p["fp32"], dst_full_sync_en=False, math_approx_mode=False
    )
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    kernels.append(
        ttnn.KernelDescriptor(
            kernel_source=str(HERE / "kernels" / "kwb_compute.cpp"),
            core_ranges=rs,
            compile_time_args=[
                bm,
                bn,
                bk,
                p["nkb"],
                p["rows_col"],
                p["diag"],
                p["alt"],
                p["sbw"],
                p["sbhc"],
                flag_addr,
            ],
            defines=[],
            runtime_args=[],
            config=cfg,
        )
    )
    desc = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io.append(out)

    ttnn.ReadDeviceProfiler(device)
    res = ttnn.generic_op(io, desc)
    ttnn.ReadDeviceProfiler(device)
    ns = 0
    for programs in ttnn.get_latest_programs_perf_data().values():
        for pr in programs:
            ns += pr.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
    got = ttnn.to_torch(res).double().reshape(nc, bm * TILE, bn * TILE)
    ref = p["nkb"] * torch.bmm(a_eff.double(), b_eff.double())
    return got, ref, ns, nc


_OUT = {}
_RES = {}


def _cells():
    spec = os.environ.get("KWB_CELLS", "row,mix8")
    return [c for c in spec.split(",") if c]


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    print("\nKWB_REPORT arch=BH clock=1350MHz (one fresh launch per cell)")
    for name, r in _RES.items():
        print(
            f"KWB {name:16s} {r['ns']:9.0f} ns  {r['cyc']:6.2f} cyc/tile-K  pcc={r['pcc']:.6f}  "
            f"bit_identical_vs_ref={r['bitid']}"
        )


@pytest.mark.parametrize("name", _cells())
def test_kwb(device, name):
    p = dict(BASE)
    p.update(CELLS[name])
    got, ref, ns, nc = _run(device, p)
    gc, rc = got - got.mean(), ref - ref.mean()
    pcc = float((gc * rc).sum() / (gc.norm() * rc.norm()))
    if ns > 0:  # the precompile collect pass runs every body once with no device result (ns 0): never a reference
        _OUT[name] = got
    bitid = "n/a"
    if ns > 0 and p["ref"] is not None and p["ref"] in _OUT:
        bitid = bool(torch.equal(got, _OUT[p["ref"]]))
    tile_k = p["bm"] * p["bn"] * p["bk"] * p["nkb"]
    cyc = ns * CLOCK_GHZ / tile_k
    _RES[name] = dict(ns=ns, cyc=cyc, pcc=pcc, bitid=bitid)
    print(f"KWBCELL {name} ns={ns} cyc/tile-K={cyc:.2f} pcc={pcc:.6f} bitid={bitid} cores={nc}")
    if p["diag"] == 0:
        assert pcc >= 0.99, pcc
        if bitid != "n/a":
            assert bitid, "not bit-identical to the row walk"

# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""epilogue_sfpu_fast micro-benchmark: the fused fp32 addcmul epilogue alone, one core, operands resident in L1.

    scripts/run_safe_pytest.sh --run-all <this file> [-k <token>]

EPI_CELLS="cfg:method[,method...];..." picks the matrix (default: the focus cell, all methods). One launch per
variant runs ITERS passes over the block; ns comes from the device profiler in-process. Correctness (PCC vs torch
fp64 >= 0.9999, rel RMS <= 0.01) is the only assertion; diagnostic methods (nosfpu / sfpuonly) are timed only.
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import importlib.util
import sys
from pathlib import Path

import pytest
import ttnn

torch = pytest.importorskip("torch")  # bench-only: the torch references

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("epi_bench_mod", HERE / "epi_bench.py")
eb = importlib.util.module_from_spec(_spec)
sys.modules["epi_bench_mod"] = eb
_spec.loader.exec_module(eb)

CLOCK_GHZ = 1.35  # BH p300c AICLK
ITERS = int(os.environ.get("EPI_ITERS", "8"))

# name -> config. focus = Qwen wo: 13 x 12 block, bf16, broadcast gate, no bias, s = 1, LoFi, fp32 DEST.
CONFIGS = {
    "focus": dict(bm=13, bn=12),
    "focus_u2dZ": dict(bm=13, bn=12, u2d_partials=True),
    "focus_u2dZR": dict(bm=13, bn=12, u2d_partials=True, u2d_residual=True),
    "scalar": dict(bm=13, bn=12, scalar=0.7),
    "bias": dict(bm=12, bn=12, bias=True),
    "bias_scalar": dict(bm=12, bn=12, bias=True, scalar=-1.5),
    "dest16": dict(bm=13, bn=12, fp32_dest=False),
    "flux": dict(bm=6, bn=10, math_fidelity=ttnn.MathFidelity.HiFi2),
    "small": dict(bm=2, bn=3),
    "focus_mat": dict(bm=13, bn=12, gate_mat=True),  # gate rows replicated (what a materializing reader lands)
    "diag_zbf16_mat": dict(bm=13, bn=12, z_bf16=True, gate_mat=True),
    "diag_zbf16": dict(bm=13, bn=12, z_bf16=True),  # diagnostic: Z as bf16 (no srcA format switch)
    "odd_n": dict(bm=4, bn=7),
    "full_gate": dict(bm=6, bn=12, gate_full=True),
    "fp32_gate_row": dict(bm=10, bn=12, gate_row_to_dest=True),
}
ALL_METHODS = ["base", "cust3", "imm3", "lreg", "lreg2", "nosfpu", "sfpuonly"]


def _cells():
    spec = os.environ.get("EPI_CELLS", "focus:" + ",".join(ALL_METHODS))
    out = []
    for item in filter(None, spec.split(";")):
        cfg, methods = item.split(":")
        out += [(cfg, m) for m in methods.split(",")]
    return out


_RESULTS = {}
_BASE_OUT = {}


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    print("\nEPI_REPORT arch=BH clock=1350MHz cores=1 iters=%d (steady state, one launch per variant)" % ITERS)
    for (cfg, m), r in _RESULTS.items():
        print(
            f"EPI {cfg:14s} {m:9s} {r['ns']:10.0f} ns  {r['cyc']:6.1f} cyc/tile  pcc={r['pcc']:.7f} "
            f"rel_rms={r['rms']:.5f} maxdiff_vs_base={r['maxd']}"
        )


def _inputs(device, cfg, seed=0):
    torch.manual_seed(seed)
    bm, bn = cfg["bm"], cfg["bn"]
    H, W = bm * 32, bn * 32
    z = torch.randn(H, W, dtype=torch.float32)
    r = torch.randn(H, W).bfloat16().float()
    if cfg.get("z_bf16"):
        z = z.bfloat16().float()
    t = {"Z": eb.to_dev(z, ttnn.bfloat16 if cfg.get("z_bf16") else ttnn.float32, device)}
    t["R"] = eb.to_dev(r, ttnn.bfloat16, device)
    if cfg.get("gate_full"):
        g = torch.randn(H, W).bfloat16().float()
        t["G"] = eb.to_dev(g, ttnn.bfloat16, device)
        g_eff = g
    elif cfg.get("gate_row_to_dest"):
        g_row = torch.randn(1, W, dtype=torch.float32)
        t["G"] = eb.to_dev(g_row.expand(32, W).contiguous(), ttnn.float32, device)  # materialized (reader's job)
        g_eff = g_row
    else:
        g_tiles = torch.randn(32, W).bfloat16().float()  # only row 0 is the gate; rows 1..31 must be ignored
        if cfg.get("gate_mat", True):  # replicated rows: what a materializing reader lands (bcast of row 0 is equal)
            g_tiles = g_tiles[0:1].expand(32, W).contiguous()
        t["G"] = eb.to_dev(g_tiles, ttnn.bfloat16, device)
        g_eff = g_tiles[0:1]
    b_eff = 0.0
    if cfg.get("bias"):
        b_tiles = torch.randn(32, W).bfloat16().float()
        t["BIAS"] = eb.to_dev(b_tiles, ttnn.bfloat16, device)
        b_eff = b_tiles[0:1]
    s = cfg.get("scalar", 1.0)
    ref = r.double() + s * (z.double() + (b_eff.double() if torch.is_tensor(b_eff) else 0.0)) * g_eff.double()
    return t, ref


def _measure(device, fn):
    ttnn.ReadDeviceProfiler(device)
    out = fn()
    ttnn.ReadDeviceProfiler(device)
    ns = 0
    for programs in ttnn.get_latest_programs_perf_data().values():
        for p in programs:
            ns += p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
    return out, ns


@pytest.mark.parametrize("cell", _cells(), ids=lambda c: f"{c[0]}-{c[1]}")
def test_epi(device, cell):
    cfg_name, method = cell
    cfg = CONFIGS[cfg_name]
    t, ref = _inputs(device, cfg)
    kw = {k: v for k, v in cfg.items() if k not in ("bias", "scalar", "z_bf16", "gate_mat")}
    out, ns = _measure(
        device, lambda: eb.run(device, t, method=method, iters=ITERS, scalar=cfg.get("scalar", 1.0), **kw)
    )
    got = ttnn.to_torch(out).double()
    ref = ref.double()
    gc = got - got.mean()
    rc = ref - ref.mean()
    pcc = float((gc * rc).sum() / (gc.norm() * rc.norm()))
    rms = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    if method == "base":
        _BASE_OUT[cfg_name] = got
    maxd = float((got - _BASE_OUT[cfg_name]).abs().max()) if cfg_name in _BASE_OUT else float("nan")
    tiles = cfg["bm"] * cfg["bn"] * ITERS
    _RESULTS[(cfg_name, method)] = dict(ns=ns, cyc=ns * CLOCK_GHZ / tiles, pcc=pcc, rms=rms, maxd=maxd)
    print(
        f"EPI {cfg_name} {method} ns={ns} cyc/tile={ns * CLOCK_GHZ / tiles:.1f} pcc={pcc:.7f} rms={rms:.5f} maxd={maxd}"
    )
    if method not in eb.DIAGNOSTIC:
        assert pcc >= 0.9999 and rms <= 0.01, (pcc, rms)

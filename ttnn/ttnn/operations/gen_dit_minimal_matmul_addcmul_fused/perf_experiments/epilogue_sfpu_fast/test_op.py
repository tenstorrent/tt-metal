# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""epilogue_sfpu_fast whole-op check: a model call through the REAL op (baseline) and through this experiment's COPY
(op_copy/, GM_EPI_FAST), same inputs, in one device session. Prints device-kernel ns (in-process profiler), PCC / rel
RMS vs torch fp64 and the max abs diff copy vs real (the epilogue's only difference).

    scripts/run_safe_pytest.sh --run-all --import-mode=prepend <this file> -k "M4096_K4096_N4096"

OPC_KNOBS="NAME=VALUE;..." overrides copy program-descriptor knobs (e.g. EPILOGUE_FAST=1). Correctness is the only
assertion (PCC >= 0.999, and the copy's rel RMS within 2 % of the real op's).
"""

import os

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import ast
import importlib.util
import sys
from pathlib import Path

import pytest
import ttnn

torch = pytest.importorskip("torch")  # bench-only: the torch references

HERE = Path(__file__).parent
_spec = importlib.util.spec_from_file_location(
    "feature_spec_gm", Path.cwd() / "eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/feature_spec.py"
)
_fs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fs)
LOOSE_CASES = _fs.LOOSE_CASES


def _load_copy():
    name = "gm_esf_op_copy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, HERE / "op_copy" / "__init__.py", submodule_search_locations=[str(HERE / "op_copy")]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ops():
    from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import gen_dit_minimal_matmul_addcmul_fused as real

    mod = _load_copy()
    pd = sys.modules["gm_esf_op_copy.gen_dit_minimal_matmul_addcmul_fused_program_descriptor"]
    for item in filter(None, os.environ.get("OPC_KNOBS", "").split(";")):
        k, v = item.split("=", 1)
        assert hasattr(pd, k), k
        setattr(pd, k, ast.literal_eval(v))
    return {"real": real, "copy": mod.gen_dit_minimal_matmul_addcmul_fused}


def _cid(case):
    a, b, _ = case["inputs"]
    m = 1
    for d in a[:-1]:
        m *= d
    return f"M{m}_K{a[-1]}_N{b[-1]}"


BF, F32, B8 = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b


def _extra(name, a, b, g, bias, fid, scalar=1.0, fp32=True, gate_dtype=BF):
    return dict(
        name=name,
        inputs=(a, b, g),
        weight_dtype=BF,
        gate_dtype=gate_dtype,
        fp32_dest_acc_en=fp32,
        bias=bias,
        extras=dict(math_fidelity=fid, scalar=scalar),
    )


EXTRA = [
    _extra("x_bias_scalar", (1, 1024, 512), (512, 768), (1, 1, 768), "bias", ttnn.MathFidelity.HiFi4, scalar=-0.75),
    _extra("x_full_gate", (1, 1024, 512), (512, 768), (1, 1024, 768), "none", ttnn.MathFidelity.HiFi4),
    _extra("x_full_bias_s", (1, 1024, 512), (512, 768), (1, 1024, 768), "bias", ttnn.MathFidelity.HiFi4, scalar=0.5),
    _extra("x_dest16", (1, 1024, 512), (512, 768), (1, 1, 768), "none", ttnn.MathFidelity.HiFi4, fp32=False),
    _extra("x_dest16_bias_s", (1, 1024, 512), (512, 768), (1, 1, 768), "bias", ttnn.MathFidelity.HiFi4, 1.5, False),
    _extra("x_fp32_gate", (1, 256, 512), (512, 384), (1, 1, 384), "bias", ttnn.MathFidelity.HiFi4, gate_dtype=F32),
    _extra("x_bfp8_gate", (1, 512, 1024), (1024, 768), (1, 1, 768), "none", ttnn.MathFidelity.HiFi4, gate_dtype=B8),
    _extra("x_multiblock", (1, 4096, 1024), (1024, 3072), (1, 1, 3072), "none", ttnn.MathFidelity.HiFi2),
    _extra("x_odd", (1, 416, 352), (352, 224), (1, 1, 224), "bias", ttnn.MathFidelity.HiFi4, scalar=2.0),
]
CASES = [(f"L{i}_{_cid(c)}", c) for i, c in enumerate(LOOSE_CASES)] + [(c["name"], c) for c in EXTRA]
ORDER = os.environ.get("OPC_ORDER", "real,copy").split(",")
_OUT = {}
_RES = []


@pytest.fixture(scope="module", autouse=True)
def _report():
    yield
    print("\nOPC_REPORT arch=BH clock=1350MHz (one fresh launch per variant)")
    for r in _RES:
        print("OPC {cid:28s} {op:4s} {ns:10.0f} ns  pcc={pcc:.6f} rel_rms={rms:.5f} maxdiff_vs_real={maxd}".format(**r))


def _measure(device, fn):
    ttnn.ReadDeviceProfiler(device)
    out = fn()
    ttnn.ReadDeviceProfiler(device)
    ns = 0
    for programs in ttnn.get_latest_programs_perf_data().values():
        for p in programs:
            ns += p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
    return out, ns


@pytest.mark.parametrize("op_name", ORDER)
@pytest.mark.parametrize("cid,case", CASES, ids=[c[0] for c in CASES])
def test_op(device, cid, case, op_name):
    fn = _ops()[op_name]
    torch.manual_seed(0)
    a_shape, b_shape, g_shape = case["inputs"]
    ex = case["extras"]
    n = b_shape[-1]
    to = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    a_t = torch.randn(a_shape)
    b_t = torch.randn(b_shape) / (b_shape[0] ** 0.5)
    r_t = torch.randn(list(a_shape[:-1]) + [n])
    g_t = torch.randn(g_shape)
    z_t = torch.randn(1, n) if case["bias"] == "bias" else None
    A, B = to(a_t), to(b_t, case["weight_dtype"])
    R, G = to(r_t, case["weight_dtype"]), to(g_t, case["gate_dtype"])
    Z = to(z_t, case["weight_dtype"]) if z_t is not None else None
    fid = ex["math_fidelity"]
    if isinstance(fid, str):
        fid = getattr(ttnn.MathFidelity, fid.split(".")[-1])
    ckc = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=fid,
        math_approx_mode=str(ex.get("math_approx_mode", False)) == "True",
        fp32_dest_acc_en=case["fp32_dest_acc_en"],
        packer_l1_acc=True,
    )
    scalar = float(ex.get("scalar", 1.0))
    out, ns = _measure(device, lambda: fn(A, B, scalar, R, G, Z, compute_kernel_config=ckc))
    rd = lambda t: ttnn.to_torch(t).double()
    mm = rd(A).reshape(-1, a_shape[-1]) @ rd(B).reshape(b_shape[-2], n)
    if Z is not None:
        mm = mm + rd(Z).reshape(1, n)
    ref = rd(R).reshape(-1, n) + scalar * mm * rd(G).reshape(-1, n)
    got = ttnn.to_torch(out).double().reshape(-1, n)
    gc, rc = got - got.mean(), ref - ref.mean()
    pcc = float((gc * rc).sum() / (gc.norm() * rc.norm()))
    rms = float((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
    maxd = float("nan")
    if op_name == "real":
        _OUT[cid] = (got, rms)
    elif cid in _OUT:
        maxd = float((got - _OUT[cid][0]).abs().max())
    _RES.append(dict(cid=cid, op=op_name, ns=ns, pcc=pcc, rms=rms, maxd=maxd))
    if op_name == "copy":
        pd = sys.modules["gm_esf_op_copy.gen_dit_minimal_matmul_addcmul_fused_program_descriptor"]
        geom, grid, blk, _ = pd.plan(A, B, out, case["fp32_dest_acc_en"], device, R, G, Z, fid)
        print(
            f"OPCPLAN {cid} grid={grid.grid_m}x{grid.grid_n} blk={blk.block_m_tiles}x{blk.block_n_tiles}x"
            f"{blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} wres={blk.weight_resident} "
            f"ares={blk.act_resident} rows={getattr(blk, 'rows_resident', '?')} split={pd.r1a_split(geom, grid, blk)}"
        )
    print(f"OPC {cid} {op_name} ns={ns} pcc={pcc:.6f} rel_rms={rms:.5f} maxd={maxd}")
    assert pcc >= 0.999
    if op_name == "copy" and cid in _OUT:
        assert rms <= _OUT[cid][1] * 1.02 + 1e-6, (rms, _OUT[cid][1])

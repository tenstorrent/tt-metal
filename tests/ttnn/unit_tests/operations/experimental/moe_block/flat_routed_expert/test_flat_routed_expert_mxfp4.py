# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT (see the op's MXFP4.md): MXFP4 expert weights converted to bfp8 on the fly, on one Blackhole chip.

Each case runs the op three times over the same inputs: MXFP4, bfp8 holding the same weights exactly, and bfp4 converted
from them. The MXFP4 output must be bit-identical to bfp8's; the log has every leg's device time (nan where the
real-time profiler gives no records) and its error against torch. Weights: random MXFP4, or a real checkpoint's first four experts of a layer (its shape must be the case's):

    MXFP4_WEIGHTS=<safetensors file or checkpoint directory> [MXFP4_LAYER=12] pytest <this file> -k dsv41_flash"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from tt_py_test_utils_common.moe_block_op_checks import PERF_RUNS, median_us, op_device_times

from . import mxfp4_pack
from . import test_flat_routed_expert_checks as checks

# The plan's memory split with MXFP4: tiles in the decoded rings (gate/up MX, down MXD), the raw rings (RING experts on
# gate/up, DRING percent of a load on down), the x ring (XR blocks) and the row tiles a sub-block (MT).
SETTINGS = {
    "k3": dict(RING=1, DRING=50, MX=624, MXD=608),
    "dsv41_flash": dict(RING=1, DRING=56, XR=24, MT=1, MX=816, MXD=720),
}
CASES = [
    checks.FlatCase("k3", "4x4", 2560, "uniform"),
    checks.FlatCase("k3", "4x4", 10240, "uniform"),
    checks.FlatCase("k3", "8x4", 5120, "uniform"),
    checks.FlatCase("dsv41_flash", "4x4", 2560, "uniform"),
    checks.FlatCase("dsv41_flash", "4x4", 10240, "uniform"),
    checks.FlatCase("dsv41_flash", "8x4", 5120, "uniform"),
    checks.FlatCase("dsv41_flash", "8x4", 10240, "uniform"),
    checks.FlatCase("dsv41_flash", "8x4", 5120, "zipf"),
]


def _run(device, case, leg, codes, exact, inputs):
    """(live rows, relative error against torch, us) of one leg."""
    md = checks.cases.MODELS[case.model]
    x, counts, regions, gids, spans = inputs
    n = len(exact)
    weights = "uninitialized" if leg == "mxfp4" else [[exact[e % n] for e in range(len(gids))]]
    op = checks.weights_py.FlatRoutedExpert(
        device,
        weights,
        m=case.chunk,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        wdtype="bf8" if leg == "bfp8" else "bf4",
        pin=0,
        layout=dict(x_bf16=False, h_bf16=False, down_projection_k_split=1),
    )
    if leg == "mxfp4":
        gate_up, down = mxfp4_pack.banks_of(codes, op.lay, len(gids))
        op.w_gu = mxfp4_pack.replace(op.w_gu, gate_up, device)
        op.w_d = mxfp4_pack.replace(op.w_d, down, device)
    args = [
        checks._rm(x, ttnn.bfloat16, device),
        checks._rm(counts, ttnn.uint32, device),
        checks._rm(regions, ttnn.uint32, device),
    ]
    call = lambda: op(*args, math_fidelity=0, y_row_major=True, down_fp32=True)  # noqa: E731
    out = call()
    y = ttnn.to_torch(out).reshape(-1, md["H"]).float()
    ttnn.deallocate(out)
    try:
        times = op_device_times(device, lambda: [ttnn.deallocate(call()) for _ in range(PERF_RUNS)], checks.FLAT_OPS)
        us = median_us(times["flat_routed_expert"])
    except RuntimeError as e:  # (some machines give no real-time profiler records)
        if "Real-time profiler" not in str(e):
            raise
        us = float("nan")
    got, want = [], []
    for e, (o, c) in enumerate(spans[:n]):
        rows = min(c, 64)
        xe = x[o : o + rows].to(torch.bfloat16).float()
        gate, up, dn = exact[e % n]
        want.append(checks.weights_py.act_ref(xe @ gate, xe @ up, md["act"]) @ dn)
        got.append(y[o : o + rows])
    got, want = torch.cat(got), torch.cat(want)
    for t in args + [op.w_gu, op.w_d, op.gidx, op.done]:
        ttnn.deallocate(t)
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    live = torch.cat([y[o : o + c] for o, c in spans])
    return live, float((got - want).norm() / want.norm()), us


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", checks.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", checks._params(CASES))
def test_flat_expert_mxfp4(device, case, monkeypatch):
    checks._skip_unless_supported(device)
    md = checks.cases.MODELS[case.model]
    path, layer = os.environ.get("MXFP4_WEIGHTS"), os.environ.get("MXFP4_LAYER")
    if path:
        codes = mxfp4_pack.load(path, None if layer is None else int(layer))
    else:
        codes = mxfp4_pack.random_experts(md["H"], md["I"])
    if tuple(codes[0][0][0].shape) != (md["H"], md["I"]):
        pytest.skip(f"the weights are {tuple(codes[0][0][0].shape)}, not {case.model}'s")
    exact = [tuple(mxfp4_pack.values(m) for m in (gate, up, down)) for gate, down, up in codes]
    inputs = checks._inputs(case)
    monkeypatch.setenv("FLAT_LAB_ACT", "1")  # the cheaper activation, on every leg
    res = {leg: _run(device, case, leg, codes, exact, inputs) for leg in ("bfp4", "bfp8")}
    for k, v in SETTINGS[case.model].items():
        monkeypatch.setenv(f"FLAT_LAB_{k}", str(v))
    res["mxfp4"] = _run(device, case, "mxfp4", codes, exact, inputs)
    for leg, (_, err, us) in res.items():
        logger.info(f"MXFP4 {case.id} {'real' if path else 'random'} weights, {leg}: {us:.1f} us, error {err:.2%}")
    assert torch.isfinite(res["mxfp4"][0]).all()
    assert torch.equal(res["mxfp4"][0], res["bfp8"][0]), "MXFP4 and bfp8 outputs differ"

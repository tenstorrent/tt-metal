# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E4: Ergo's routed experts on the flat routed expert, the shape we want: NON-gated, h = relu(x @ up)^2,
y = h @ down, H 8192, I 4096, bf4 weights; y (not normed) to DRAM. One chip, its local experts (4x4: 16, 8x4: 8),
uniform routing.

Lab switches (shared build, env-gated, off by default): FLAT_LAB_NONGATED=1 (planner: up tiles only, np = tiles a core;
gate_up_compute.cpp SE_NG: relu2 in place), FLAT_LAB_GU_FULL_SYNC=1 (128-row sub-blocks in a full-sync DST, E1b),
FLAT_LAB_XSLOTS (x ring), FLAT_LAB_ND_MAX (down cores), FLAT_LAB_DRING (down ring, experts), FLAT_LAB_MTD (down sub-block
row tiles), FLAT_LAB_PROF=1 (wait accounting, e4_timeline.py). This file sets the v1 layout (E4_V0=1: v0's).

  acc:  test_e4_accuracy - PCC per expert vs torch on bf4-rounded weights (and vs fp32 weights, logged)
  perf: test_e4_perf     - E4_CALLS calls; device time from tracy (--profile, fast dispatch)
Env: E4_CASES "stage:chunk[:routing],..." (routing: test_flat_routed_expert_checks.ROUTINGS) (default 4x4:5120,4x4:10240,8x4:10240), E4_CALLS.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("FLAT_LAB_NONGATED", "1")
# The best measured layout on the 11 x 10 grid (results/E4.md "v1"): 37 down cores x 7 columns, a 1.9-expert down ring,
# gate/up sub-blocks of 128 rows (full-sync DST) sent to the down side as 32-row sub-blocks (3 h buffers), x ring 12.
for _k, _v in (("FLAT_LAB_ND_MAX", "37"), ("FLAT_LAB_DRING", "1.9"), ("FLAT_LAB_MTD", "1"), ("FLAT_LAB_XSLOTS", "12")):
    if os.environ.get("E4_V0") != "1":
        os.environ.setdefault(_k, _v)
os.environ.setdefault("FLAT_LAB_DRING", "1.0")  # (v0, E4_V0=1: one expert; I 4096 down slices are 590 KB a core)
if os.environ.get("E4_FULL_SYNC", "1") == "1":
    os.environ.setdefault("FLAT_LAB_GU_FULL_SYNC", "1")

import pytest
import torch
import ttnn
from loguru import logger

from models.common.utility_functions import comp_pcc

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert"))
import test_flat_routed_expert_checks as chk  # noqa: E402

chk.cases.MODELS.setdefault("ergo", dict(name="Ergo", H=8192, I=4096, E=256, K=8, act="silu"))


def _custom_counts(md, pc, chunk, seed):
    """E4_COUNTS="a,b,...": the chip's experts' rows (the rest 0)."""
    c = [int(v) for v in os.environ["E4_COUNTS"].split(",")]
    return (c + [0] * pc["epc"])[: pc["epc"]]


chk.ROUTINGS.setdefault("custom", _custom_counts)


def _uniform_n(n_act, rows):
    """'u<E>x<R>': E active experts of R rows each (the rest 0) - the utilization sweep."""
    return lambda md, pc, chunk, seed: ([rows] * n_act + [0] * pc["epc"])[: pc["epc"]]


for _f in (x.split(":") for x in os.environ.get("E4_CASES", "").split(",") if x.count(":") >= 2):
    if _f[2].startswith("u") and "x" in _f[2]:
        _e, _r = _f[2][1:].split("x")
        chk.ROUTINGS.setdefault(_f[2], _uniform_n(int(_e), int(_r)))
    elif _f[2].startswith("k"):  # 'k<c0>_<c1>_..': explicit per-expert rows (a block chip's routing)
        _c = [int(v) for v in _f[2][1:].split("_")]
        chk.ROUTINGS.setdefault(_f[2], lambda md, pc, chunk, seed, _c=_c: (_c + [0] * pc["epc"])[: pc["epc"]])

CASES = [
    chk.FlatCase("ergo", f[0], int(f[1]), f[2] if len(f) > 2 else "uniform")
    for f in (x.split(":") for x in os.environ.get("E4_CASES", "4x4:5120,4x4:10240,8x4:10240").split(","))
]
CALLS = int(os.environ.get("E4_CALLS", "6"))


def _setup(case, device):
    md = chk.cases.MODELS[case.model]
    x, c_, r_, gids, spans = chk._inputs(case)
    wsets = chk.cases.weight_sets(md["H"], md["I"])
    ng_sets = [(None, wu, wd) for _, wu, wd in wsets]  # (no gate)
    op = chk.weights_py.FlatRoutedExpert(
        device,
        [[ng_sets[e % chk.cases.N_W] for e in range(len(gids))]],
        m=case.chunk,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act="silu",  # (unused under SE_NG)
        pin=int(os.environ.get("E4_PIN", "0")),
    )
    assert op.lay.get("ng"), "the plan is not non-gated: FLAT_LAB_NONGATED not seen by the planner"
    args = (chk._rm(x, ttnn.bfloat16, device), chk._rm(c_, ttnn.uint32, device), chk._rm(r_, ttnn.uint32, device))
    keys = ("np", "mt", "mt_d", "nk_gu", "nd", "x_slots", "hbuf", "arena_bytes")
    plan = {k: op.lay[k] for k in keys if k in op.lay}
    plan.update(n_gu=len(op.lay["gu"]), n_down=len(op.lay["down"]), pcd=max(op.lay["pcds"]))
    logger.info(f"E4 {case.id}: {len(gids)} experts, rows {[c for _, c in spans]} (total {sum(c for _, c in spans)})")
    logger.info(f"E4 PLAN {case.id}: {plan}")
    return op, args, (x, spans), wsets


def _dump_roles(case, device, op):
    """The plan's role cores in virtual coordinates (the profiler log's core_x / core_y), for e4_timeline.py."""
    import json

    def virt(c):
        v = device.worker_core_from_logical_core(ttnn.CoreCoord(int(c[0]), int(c[1])))
        return [v.x, v.y]

    roles = {r: [virt(c) for c in op.lay[r]] for r in ("gu", "down", "relays") if r in op.lay}
    out = Path(os.environ.get("TT_METAL_PROFILER_DIR", "generated/profiler")) / f"e4_roles_{case.id}.json"
    out.write_text(json.dumps({"case": case.id, "calls": CALLS, "roles": roles}))
    logger.info(f"E4 ROLES {case.id}: {out}")


def _ref(xe, wu, wd):
    return torch.relu(xe @ wu).square() @ wd


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e4_accuracy(device, case):
    chk._skip_unless_supported(device)
    op, args, (x, spans), wsets = _setup(case, device)
    y = ttnn.to_torch(op(*args)).float()
    q = lambda w: ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()  # noqa: E731
    wq = [(q(wu), q(wd)) for _, wu, wd in wsets]
    worst, worst32 = (1.0, None), 1.0
    bad = []
    for e, (o, c) in enumerate(spans):
        if not c:
            continue
        xe = x[o : o + c].to(torch.bfloat16).float()
        got = y[o : o + c]
        assert torch.isfinite(got).all(), f"{case.id}: expert {e} non-finite"
        ok, pcc = comp_pcc(_ref(xe, *wq[e % chk.cases.N_W]), got, 0.99)
        _, pcc32 = comp_pcc(_ref(xe, *wsets[e % chk.cases.N_W][1:]), got, 0.0)
        worst = min(worst, (float(pcc), e))
        worst32 = min(worst32, float(pcc32))
        if not ok:  # (which 32-row tiles are wrong, and do they match another expert's rows?)
            ref_e = _ref(xe, *wq[e % chk.cases.N_W])
            tiles = [(t, float(comp_pcc(ref_e[t * 32 : (t + 1) * 32], got[t * 32 : (t + 1) * 32], 0.0)[1]))
                     for t in range(-(-c // 32))]
            logger.error(f"E4 DEBUG {case.id} expert {e}: per row tile pcc {[(t, round(v, 3)) for t, v in tiles]}")
        if not ok:
            bad.append((e, c, o, round(float(pcc), 4)))
            continue
    assert not bad, f"{case.id}: experts (e, rows, offset, pcc) wrong: {bad}"
    logger.info(f"E4 ACCURACY {case.id}: worst expert pcc {worst[0]:.5f} (expert {worst[1]}) vs bf4 weights; "
                f"{worst32:.5f} vs fp32 weights")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e4_determinism(device, case):
    """E4_CALLS calls on the same inputs: every output bit-identical to the first."""
    chk._skip_unless_supported(device)
    op, args, (x, spans), _ = _setup(case, device)
    y0 = ttnn.to_torch(op(*args))
    rows = [r for o, c in spans for r in range(o, o + c)]
    for i in range(1, CALLS):
        y = ttnn.to_torch(op(*args))
        diff = (y[rows] != y0[rows]).any(dim=-1).nonzero().flatten().tolist()
        assert not diff, f"{case.id}: call {i} differs from call 0 in {len(diff)} token rows (first {diff[:5]})"
    logger.info(f"E4 DETERMINISM {case.id}: {CALLS} calls bit-identical")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e4_perf(device, case):
    chk._skip_unless_supported(device)
    op, args, _, _ = _setup(case, device)
    _dump_roles(case, device, op)
    for _ in range(CALLS):
        ttnn.deallocate(op(*args))
    ttnn.synchronize_device(device)

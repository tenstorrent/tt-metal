# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Lab E1: today's flat routed expert (no kernel changes) at Ergo's width, as a proxy: gated SiLU, H 8192, I 2048
(gate + up bytes = Ergo's up matrix). One chip, 8 local experts (the Galaxy 8x4 per-chip load), uniform routing,
chunks 5120 / 10240 / 20480 -> ~160 / 320 / 640 rows an expert. GLM-5.3 (H 6144) at the same loads for comparison.

The model is registered into the shared tests' flat_cases.MODELS at import (no shared file edited).

  plan:  test_e1_plan      - the planner's layout at each (model, chunk), or its exact error
  acc:   test_e1_accuracy  - the shared accuracy check (PCC 0.99 per expert vs torch on bfp4 weights)
  perf:  test_e1_perf      - E1_CALLS calls (1 warm + 5), device time from the tracy CSV (--profile, FAST dispatch:
                             under --slow the CSV's duration includes ~770 us of serial core launch, see results/E1.md)
  wall:  test_e1_wall      - fast-dispatch wall clock of 20 back-to-back calls (cross-check)
  ab:    test_e1_wall_arena - the plan under smaller arena budgets (forces GLM onto 64-row sub-blocks)
  probe: test_e1_arena_probe
"""

import os
import sys
from pathlib import Path

import pytest
import ttnn
from loguru import logger

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "tests/ttnn/unit_tests/operations/experimental/moe_block/flat_routed_expert"))
import test_flat_routed_expert_checks as chk  # noqa: E402

chk.cases.MODELS.setdefault("ergo_proxy", dict(name="Ergo-proxy", H=8192, I=2048, E=256, K=8, act="silu"))

MODELS = os.environ.get("E1_MODELS", "ergo_proxy,glm53").split(",")
CHUNKS = [int(c) for c in os.environ.get("E1_CHUNKS", "5120,10240,20480").split(",")]
CALLS = int(os.environ.get("E1_CALLS", "6"))
CASES = [chk.FlatCase(m, "8x4", c, "uniform") for m in MODELS for c in CHUNKS]


def _plan_summary(op, device):
    lay = op.lay
    bank = device.allocator().get_bank_size(ttnn.BufferType.L1) if hasattr(device, "allocator") else None
    keys = ("n_rd", "n_rd_sg", "np", "nu", "mt", "rg", "nk_gu", "nd", "pcds", "hbuf", "gu_pieces", "d_ch", "arena_bytes")
    s = {k: lay[k] for k in keys if k in lay}
    s.update(n_gu=len(lay["gu"]), n_relays=len(lay["relays"]), n_down=len(lay["down"]))
    return s, bank


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e1_plan(device, case):
    chk._skip_unless_supported(device)
    md = chk.cases.MODELS[case.model]
    mb = ttnn._ttnn.operations.experimental.moe_block
    try:
        plan = mb.flat_routed_expert_plan(device, md["H"], md["I"], 8, md["E"], case.chunk)
    except Exception as e:  # (a result: record it)
        logger.error(f"E1 PLAN {case.id}: FAILED: {e}")
        raise
    lay = plan.as_dict()
    keys = ("n_rd", "n_rd_sg", "np", "nu", "mt", "rg", "nk_gu", "nd", "pcds", "hbuf", "gu_pieces", "d_ch", "arena_bytes")
    s = {k: lay[k] for k in keys if k in lay}
    s.update(n_gu=len(lay["gu"]), n_relays=len(lay["relays"]), n_down=len(lay["down"]))
    g = device.compute_with_storage_grid_size()
    logger.info(f"E1 PLAN {case.id} grid {g.x}x{g.y}: {s}")
    logger.info(f"E1 PLAN {case.id} gu={lay['gu']} relays={lay['relays']} down={lay['down']}")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e1_accuracy(device, case):
    chk.test_flat_expert_accuracy(device, case)


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e1_perf(device, case):
    chk._skip_unless_supported(device)
    op, args, (x, spans), _ = chk._setup(case, device)
    logger.info(f"E1 PERF {case.id}: rows {[c for _, c in spans]} plan {_plan_summary(op, device)[0]}")
    for _ in range(CALLS):
        ttnn.deallocate(op(*args))
    ttnn.synchronize_device(device)
    op.close()


@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("model", MODELS)
def test_e1_arena_probe(device, model):
    """A tiny arena budget makes the planner throw with every (rows, h buffers) it tried and its bytes / error."""
    md = chk.cases.MODELS[model]
    mb = ttnn._ttnn.operations.experimental.moe_block
    bank = device.allocator().get_bank_size(ttnn.BufferType.L1) if hasattr(device, "allocator") else None
    logger.info(f"E1 ARENA {model}: L1 bank {bank}")
    for budget in (1 << 30, 4096):
        try:
            p = mb.flat_routed_expert_plan(
                device, md["H"], md["I"], 8, md["E"], 10240, layout=mb.FlatLayoutOptions(arena_bytes=budget)
            )
            logger.info(f"E1 ARENA {model} budget {budget}: mt {p.as_dict()['mt']} arena {p.as_dict()['arena_bytes']}")
        except Exception as e:
            logger.info(f"E1 ARENA {model} budget {budget}: {e}")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e1_wall(device, case):
    """Cross-check (fast dispatch): wall clock of N back-to-back calls / N (the device time plus any dispatch gap)."""
    import time

    chk._skip_unless_supported(device)
    op, args, _, _ = chk._setup(case, device)
    n = int(os.environ.get("E1_WALL_N", "20"))
    out = op(*args)
    ttnn.synchronize_device(device)
    res = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n):
            out = op(*args, output=out)
        ttnn.synchronize_device(device)
        res.append((time.perf_counter() - t0) / n * 1e6)
    g = device.compute_with_storage_grid_size()
    logger.info(f"E1 WALL {case.id} grid {g.x}x{g.y}: us/call {[round(r, 1) for r in res]}")
    op.close()


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", chk.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("arena", [int(a) for a in os.environ.get("E1_ARENAS", "0,1310720,1200000,1100000").split(",")])
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_e1_wall_arena(device, case, arena):
    """A/B (fast dispatch, wall clock): the plan under a smaller arena budget (fewer h buffers / sub-block rows)."""
    import time

    chk._skip_unless_supported(device)
    md = chk.cases.MODELS[case.model]
    x, c_, r_, gids, spans = chk._inputs(case)
    wsets = chk.cases.weight_sets(md["H"], md["I"])
    try:
        op = chk.weights_py.FlatRoutedExpert(
            device, [[wsets[e % chk.cases.N_W] for e in range(len(gids))]], m=case.chunk, H=md["H"], I=md["I"],
            gids=[gids], n_global=md["E"], act=md["act"], pin=1, layout=dict(arena_bytes=arena) if arena else None)
    except Exception as e:
        logger.info(f"E1 ARENA-AB {case.id} arena {arena}: no plan ({str(e).splitlines()[-1][:300]})")
        return
    args = (chk._rm(x, ttnn.bfloat16, device), chk._rm(c_, ttnn.uint32, device), chk._rm(r_, ttnn.uint32, device))
    out = op(*args)
    ttnn.synchronize_device(device)
    res = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(20):
            out = op(*args, output=out)
        ttnn.synchronize_device(device)
        res.append((time.perf_counter() - t0) / 20 * 1e6)
    lay = op.lay
    logger.info(f"E1 ARENA-AB {case.id} arena {arena}: mt {lay['mt']} hbuf {lay['hbuf']} plan arena {lay['arena_bytes']} "
                f"us/call {[round(r, 1) for r in res]}")

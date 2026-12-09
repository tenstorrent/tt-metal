"""dispatch_glue_trim: candidate gen_move (cand_gen_move.py / cand_pd.py, copies of the op with the
d != 0 glue trimmed) vs the real op vs stock ttnn.move.

Correctness: every pinned plan of the op, real vs candidate on the same allocator state:
bit-exact values, same memory config / topology / d, identical last_plan() dicts, and values vs
stock. Host: whole-call us, median of N calls, on the focus setups (c1 above_half / above_full).
Run: scripts/run_safe_pytest.sh <this file> -s -k <token>"""
import importlib, statistics, sys, time
from pathlib import Path

import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

sys.path.insert(0, str(Path(__file__).parent))
import cand_gen_move as C  # noqa: E402
import cand_pd  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
T = importlib.import_module("tests.ttnn.unit_tests.operations.gen_move.test_gen_move_ttnn_calls")
pc = time.perf_counter_ns


def test_stage_max_d_equiv():
    for K in (0, 1, 2, 3, 4, 7):
        old = cand_pd.STAGE_MIN_CHAIN
        cand_pd.STAGE_MIN_CHAIN = K
        try:
            for region in list(range(0, 70)) + [8704, 8192, 557056, 4096 * 3 + 16]:
                m = cand_pd.l1_stage_max_d(region)
                for d in list(range(-region - 3, region + 4)) if region < 70 else range(-region - 40, region + 40, 7):
                    assert cand_pd.l1_stage_wins(region, d) == (d != 0 and -m <= d <= m), (K, region, d)
        finally:
            cand_pd.STAGE_MIN_CHAIN = K if False else old


@pytest.mark.parametrize("case", T._PLAN_CASES, ids=[c[0] for c in T._PLAN_CASES])
def test_plans_equiv(device, case):
    _, shape, dtype, mc, hole, out_mc, (kind, regime) = case
    kwargs = {} if out_mc is None else {"memory_config": out_mc}
    for rep in range(2):  # 2nd rep: warm entry, descriptor skip path
        real = T._call(device, G.gen_move, shape, dtype, ttnn.TILE_LAYOUT, mc, hole, kwargs, rep)
        real_plan = G.last_plan()
        cand = T._call(device, C.gen_move, shape, dtype, ttnn.TILE_LAYOUT, mc, hole, kwargs, rep)
        cand_plan = C.last_plan()
        assert real["error"] is None and cand["error"] is None, (real["error"], cand["error"])
        assert cand_plan == real_plan, (cand_plan, real_plan)
        assert cand_plan["kind"] == kind, cand_plan
        for k in ("shape", "padded_shape", "dtype", "layout", "memory_config", "topology", "d", "released", "programs"):
            assert cand[k] == real[k], (k, cand[k], real[k])
        assert torch.equal(T._bits(cand["values"]), T._bits(cand["ref"]))
        assert torch.equal(T._bits(cand["values"]), T._bits(real["values"]))
    print(f"\nEQUIV {case[0]} plan={cand_plan} topo={cand['topology']}")


def _focus_out(hole, device, fn, tin):
    x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    topo_in = str(x.tensor_topology())
    ref = ttnn.to_torch(x)
    out = fn(x)
    got = ttnn.to_torch(out)
    res = (torch.equal(T._bits(got), T._bits(ref)), str(out.tensor_topology()) == topo_in, out.memory_config())
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    return res


@pytest.mark.parametrize("hole", ["above_half", "above_full"])
def test_focus_correct(hole, device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    for _ in range(3):
        ok, topo_ok, _ = _focus_out(hole, device, C.gen_move, tin)
        assert ok and topo_ok
        p = C.last_plan()
        _focus_out(hole, device, G.gen_move, tin)
        assert p == G.last_plan(), (p, G.last_plan())
    print(f"\nFOCUS_OK {hole} plan={p}")


N = 60


@pytest.mark.parametrize("order", ["abc", "cba"])
@pytest.mark.parametrize("hole", ["above_half", "above_full"])
def test_host(hole, order, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    impls = {"a": ("stock", ttnn.move), "b": ("gen", G.gen_move), "c": ("cand", C.gen_move)}
    res = {}
    for ch in order:
        name, fn = impls[ch]
        tot = []
        for i in range(N + 3):
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = pc()
            out = fn(x)
            t1 = pc()
            ttnn.synchronize_device(device)
            if i >= 3:
                tot.append((t1 - t0) / 1e3)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
        res[name] = statistics.median(tot)
    print(f"\nHOST hole={hole} order={order} " + " ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)


def _cand_noskip(x):
    # ablation: addresses change every call (the descriptor patch always runs)
    for bucket in C._FAST.values():
        for e in bucket:
            if e.main is not None:
                e.main._src = None
            if e.stage is not None:
                e.stage._src = None
    return C.gen_move(x)


@pytest.mark.parametrize("hole", ["above_half", "above_full"])
def test_host_ablation(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    res = {}
    for name, fn in (
        ("gen", G.gen_move),
        ("cand_noskip", _cand_noskip),
        ("cand", C.gen_move),
        ("cand2", C.gen_move),
        ("cand_noskip2", _cand_noskip),
        ("gen2", G.gen_move),
    ):
        tot = []
        for i in range(N + 3):
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = pc()
            out = fn(x)
            t1 = pc()
            ttnn.synchronize_device(device)
            if i >= 3:
                tot.append((t1 - t0) / 1e3)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
        res[name] = statistics.median(tot)
    print(f"\nABL hole={hole} " + " ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)

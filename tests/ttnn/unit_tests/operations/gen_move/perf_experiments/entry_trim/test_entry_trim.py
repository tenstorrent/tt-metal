"""Perf 2, idea entry_trim: fewer binding calls on gen_move's host fast path.

Variants (each a full copy of gen_move.py, loaded as a sibling module of the real op, so the diff
between gen_move.py and a variant file IS the integration diff):
  base  = the real op (ttnn.operations.gen_move.gen_move)
  v1    = gen_move_v1.py: buffer_address() is the device/allocated check, key (memory_config, knobs)
          without buffer_num_pages (MRU bucket), no post-release is_allocated(), shared no-program dict
  v2    = gen_move_v2.py: v1 + the knob tuple is not read on a hit (setting any _pd attribute empties
          _FAST)
  stock = ttnn.move

Host time: scripts/run_safe_pytest.sh <this file> -k host   (ET_REV=1 reverses the impl order)
"""
import importlib, importlib.util, os, pathlib, statistics, time

import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
_HERE = pathlib.Path(__file__).parent


def _load(name):
    full = f"ttnn.operations.gen_move._et_{name}"
    spec = importlib.util.spec_from_file_location(full, _HERE / f"gen_move_{name}.py")
    m = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[full] = m
    spec.loader.exec_module(m)
    return m


V1 = _load("v1")
V2 = _load("v2")
V3 = _load("v3")
IMPLS = {"stock": ttnn.move, "base": G.gen_move, "v1": V1.gen_move, "v2": V2.gen_move, "v3": V3.gen_move}
N = 60
pc = time.perf_counter_ns


@pytest.mark.parametrize("hole", ["none", "above_half"], ids=["c1_d0", "c1_half"])
def test_host(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    order = list(IMPLS)
    if os.environ.get("ET_REV"):
        order.reverse()
    res = {}
    for impl in order:
        fn = IMPLS[impl]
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
        res[impl] = statistics.median(tot)
    print(f"\nHOST case={hole} order={','.join(order)} " + " ".join(f"{k}={res[k]:.2f}" for k in IMPLS), flush=True)


# ---- correctness: bit-exact against the stored input on every LOOSE_CASES setup ---------------
@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
@pytest.mark.parametrize("hole", ["none", "above_half", "above_full", "lowest"])
def test_values(variant, hole, device):
    fn = IMPLS[variant]
    for seed in (0, 1):  # second call is a cache hit
        torch.manual_seed(seed)
        tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
        x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ref = ttnn.to_torch(x)
        mc = x.memory_config()
        out = fn(x)
        assert not x.is_allocated()
        assert out.memory_config() == mc and out.dtype == ttnn.bfloat8_b
        got = ttnn.to_torch(out)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
        ttnn.deallocate(out)
        for k in keep:
            ttnn.deallocate(k)


# ---- error contract (same kinds as stock and as the base op) ------------------------------------
DRAM = ttnn.DRAM_MEMORY_CONFIG


def _errors(fn, device):
    out = []
    host = ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    dev = lambda: ttnn.from_torch(torch.randn(1, 1, 32, 32), dtype=ttnn.bfloat16, device=device)
    calls = (
        lambda: fn(host),
        lambda: fn(dev(), DRAM),
        lambda: fn(dev(), memory_config=3),
        lambda: fn(dev(), output_tensor=None),
        lambda: fn("not a tensor"),
        lambda: fn(host, memory_config=DRAM),
    )
    for call in calls:
        try:
            call()
            out.append(None)
        except Exception as e:  # noqa: BLE001
            out.append(type(e))
    released = dev()
    ttnn.deallocate(released)
    for kw in ({}, {"memory_config": DRAM}):
        try:
            fn(released, **kw)
            out.append(None)
        except Exception as e:  # noqa: BLE001
            out.append(type(e))
    return out


@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
def test_errors(variant, device):
    stock = _errors(ttnn.move, device)
    base = _errors(G.gen_move, device)
    ours = _errors(IMPLS[variant], device)
    print(f"\nERRORS stock={[getattr(t, '__name__', t) for t in stock]}\n base={base}\n ours={ours}")
    assert ours == base
    for s, o in zip(stock, ours):
        if s is None:
            assert o is None
        else:
            assert o is not None and issubclass(o, s), f"stock {s}, ours {o}"


# ---- registry and knob mutation between calls (the cache must stay correct) -------------------
@pytest.mark.parametrize("variant", ["v1", "v2", "v3"])
def test_registry_and_knobs(variant, device, expect_error):
    V = {"v1": V1, "v2": V2, "v3": V3}[variant]
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)

    def call(hole="above_half"):
        x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ref = ttnn.to_torch(x)
        try:
            out = V.gen_move(x)
        except Exception:
            for k in keep:
                ttnn.deallocate(k)
            if x.is_allocated():
                ttnn.deallocate(x)
            raise
        assert torch.equal(ttnn.to_torch(out).view(torch.int16), ref.view(torch.int16))
        ttnn.deallocate(out)
        for k in keep:
            ttnn.deallocate(k)
        return V.last_plan()

    call()
    call()  # hit
    saved = V.SUPPORTED["dtype"]
    V.SUPPORTED["dtype"] = [d for d in saved if d != ttnn.bfloat8_b]
    with expect_error(UnsupportedAxisValue, ".*"):
        call()
    V.SUPPORTED["dtype"] = saved
    saved.remove(ttnn.bfloat8_b)  # in-place narrowing
    with expect_error(UnsupportedAxisValue, ".*"):
        call()
    saved.insert(0, ttnn.bfloat8_b)
    call()
    V.EXCLUSIONS.append({"dtype": ttnn.bfloat8_b})
    with expect_error(ExcludedCell, ".*"):
        call()
    V.EXCLUSIONS.clear()
    call()

    # knob mutation: a new knob value must get its own entry / program
    pd = V._pd
    old = pd.NUM_MOVERS
    x = _mk(device, tin)
    e_old = _ent(V, x)
    ttnn.deallocate(x)
    pd.NUM_MOVERS = 1
    try:
        x = _mk(device, tin)
        e_new = _ent(V, x)
        ttnn.deallocate(x)
        assert e_new is not e_old and e_new.main is not e_old.main
        call()
    finally:
        pd.NUM_MOVERS = old
    x = _mk(device, tin)
    e_back = _ent(V, x)
    ttnn.deallocate(x)
    assert e_back.main is e_old.main  # program cache still keyed by knobs
    call()


def _mk(device, tin):
    mc = H.placement_config(H.PLACEMENT["shard"], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    return ttnn.from_torch(tin, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def _ent(V, x):
    if V is V3:
        return V._entry(x, None, x.spec)
    return V._entry(x, None)

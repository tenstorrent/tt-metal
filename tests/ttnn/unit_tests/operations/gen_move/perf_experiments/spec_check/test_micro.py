"""Perf 3 spec_check: micro cost of each crossing in gen_move's cache-hit verification.
Run: scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/spec_check/test_micro.py -s"""
import importlib, time, statistics
import torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
pc = time.perf_counter_ns
N = 20000


def bench(name, fn, reps=5):
    res = []
    for _ in range(reps):
        t0 = pc()
        for _ in range(N):
            fn()
        res.append((pc() - t0) / N)
    print(f"MICRO {name:40s} {statistics.median(res):8.1f} ns", flush=True)


def test_micro(device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x, keep = H.build_setup("above_half", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    y, keep2 = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    espec = y.spec  # a different object with an equal value (as a cached entry holds)
    spec = x.spec
    assert espec == spec and espec is not spec
    SUP, TAG, EXC = G.SUPPORTED, G.INPUT_TAGGERS, G.EXCLUSIONS
    dt, ly = x.dtype, x.layout
    FAST = {None: [object()]}

    bench("empty lambda", lambda: None)
    bench("x.buffer_address()", lambda: x.buffer_address())
    bench("x.spec", lambda: x.spec)
    bench("espec == spec (prebuilt)", lambda: espec == spec)
    bench("espec.__eq__(spec)", lambda: espec.__eq__(spec))
    bench("espec == x.spec", lambda: espec == x.spec)
    bench("x.spec == espec", lambda: x.spec == espec)
    bench("x.memory_config()", lambda: x.memory_config())
    bench("x.shape", lambda: x.shape)
    bench("x.padded_shape", lambda: x.padded_shape)
    bench("x.dtype", lambda: x.dtype)
    bench("x.layout", lambda: x.layout)
    bench("x.tile", lambda: x.tile)
    bench("registry check", lambda: TAG or EXC or dt not in SUP["dtype"] or ly not in SUP["layout"])
    bench("_FAST.get + bucket[0]", lambda: (lambda b: b[0] if b else None)(FAST.get(None)))
    bench("hash(spec)", lambda: hash(spec))
    bench("x.storage_type()", lambda: x.storage_type())
    bench("x.is_allocated()", lambda: x.is_allocated())
    bench("x.buffer_page_size()", lambda: x.buffer_page_size())
    bench("x.tensor_topology()", lambda: x.tensor_topology())
    for t in [x, y] + keep + keep2:
        ttnn.deallocate(t)

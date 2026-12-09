"""Per-step host timing of gen_move's Python path (perf tournament 1, coordinator breakdown)."""
import time, statistics
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H
import importlib

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
from ttnn.operations.gen_move import gen_move_program_descriptor as PD

N = 40


def med(f, setup, n=N):
    ts = []
    for i in range(n + 3):
        ctx = setup()
        t0 = time.perf_counter()
        f(ctx)
        t1 = time.perf_counter()
        ctx_cleanup(ctx)
        if i >= 3:
            ts.append((t1 - t0) * 1e6)
    return statistics.median(ts)


def ctx_cleanup(ctx):
    for t in ctx.get("free", []):
        if t.is_allocated():
            ttnn.deallocate(t)


@pytest.mark.parametrize("hole", ["none", "above_half"])
def test_host_steps(hole, device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)

    def setup():
        x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ttnn.synchronize_device(device)
        return {"x": x, "free": [x] + keep}

    x0 = setup()
    xs = x0["x"]
    steps = {
        "validate": lambda c: G.validate(c["x"], None),
        "memory_config": lambda c: c["x"].memory_config(),
        "spec": lambda c: c["x"].spec,
        "device": lambda c: c["x"].device(),
        "topology": lambda c: c["x"].tensor_topology(),
        "buffer_address": lambda c: c["x"].buffer_address(),
        "num_pages": lambda c: c["x"].buffer_num_pages(),
        "region_bytes": lambda c: PD.region_bytes(c["x"].spec, device),
        "cache_key": lambda c: G._cache_key(c["x"], "l1_self"),
        "mc_eq": lambda c: c["x"].memory_config() == c["x"].memory_config(),
        "dealloc_decorated": lambda c: ttnn.deallocate(c["x"], force=True),
        "dealloc_raw": lambda c: ttnn._ttnn.operations.core.deallocate(c["x"], True),
    }
    ctx_cleanup(x0)
    for name, f in steps.items():
        print(f"\nHOSTSTEP hole={hole} {name} {med(f, setup):.2f} us", flush=True)

    spec_holder = {}

    def setup_alloc():
        c = setup()
        spec_holder["spec"] = c["x"].spec
        ttnn.deallocate(c["x"], force=True)
        return c

    def alloc_dec(c):
        c["free"].append(ttnn.allocate_tensor_on_device(spec_holder["spec"], device))

    def alloc_raw(c):
        c["free"].append(ttnn._ttnn.operations.core.allocate_tensor_on_device(spec_holder["spec"], device))

    print(f"\nHOSTSTEP hole={hole} alloc_decorated {med(alloc_dec, setup_alloc):.2f} us", flush=True)
    print(f"\nHOSTSTEP hole={hole} alloc_raw {med(alloc_raw, setup_alloc):.2f} us", flush=True)

    def full(c):
        c["free"].append(G.gen_move(c["x"]))

    def stock(c):
        c["free"].append(ttnn.move(c["x"]))

    print(f"\nHOSTSTEP hole={hole} FULL_gen {med(full, setup):.2f} us", flush=True)
    print(f"\nHOSTSTEP hole={hole} FULL_stock {med(stock, setup):.2f} us", flush=True)

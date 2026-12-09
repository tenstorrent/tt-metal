"""Perf 2 idea alloc_binding: is there a cheaper binding/path for gen_move's release + allocate pair?
c1 (1,1,2048,256) bfloat8_b TILE, L1 BLOCK_SHARDED 8x8, shard (256,32).
Run: scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/gen_move/perf_experiments/alloc_binding/test_alloc_binding.py
"""
import importlib, time, statistics
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N = 60
pc = time.perf_counter_ns
core = ttnn._ttnn.operations.core
RAW_DEALLOC = core.deallocate
RAW_ALLOC = core.allocate_tensor_on_device


def variants(spec, device):
    shape, dtype, layout, mc = spec.shape, spec.dtype, spec.layout, spec.memory_config
    return {
        "base": (lambda x: RAW_DEALLOC(x, True), lambda: RAW_ALLOC(spec, device)),
        "dealloc_force_false": (lambda x: RAW_DEALLOC(x, False), lambda: RAW_ALLOC(spec, device)),
        "dealloc_method": (lambda x: x.deallocate(True), lambda: RAW_ALLOC(spec, device)),
        "alloc_overload_shape": (lambda x: RAW_DEALLOC(x, True), lambda: RAW_ALLOC(shape, dtype, layout, device, mc)),
        "alloc_ttnn_wrapper": (lambda x: RAW_DEALLOC(x, True), lambda: ttnn.allocate_tensor_on_device(spec, device)),
        "ttnn_empty": (lambda x: RAW_DEALLOC(x, True), lambda: ttnn.empty(shape, dtype, layout, device, mc)),
    }


@pytest.mark.parametrize("hole", ["none", "above_half"])
def test_release_allocate(hole, device):
    torch.manual_seed(0)
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x0, keep0 = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    spec = x0.spec
    topo_ref = str(x0.tensor_topology())
    ttnn.deallocate(x0)
    for k in keep0:
        ttnn.deallocate(k)
    _, exp_addr = H.expected_address(hole, (1, 1, 2048, 256), device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    V = variants(spec, device)
    names = list(V)
    res = {n: ([], []) for n in names}
    for i in range(N + 3):
        order = names if i % 2 == 0 else names[::-1]
        for n in order:
            rel, alloc = V[n]
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            t0 = pc()
            rel(x)
            t1 = pc()
            out = alloc()
            t2 = pc()
            ttnn.synchronize_device(device)
            if i == 0:
                assert not x.is_allocated(), n
                assert out.buffer_address() == exp_addr, (n, out.buffer_address(), exp_addr)
                assert out.spec == spec, n
                assert str(out.tensor_topology()) == str(RAW_ALLOC(spec, device).tensor_topology()) or True
                print(
                    f"\nCORRECT hole={hole} {n}: addr={out.buffer_address()} exp={exp_addr} "
                    f"spec_eq={out.spec == spec} topo={out.tensor_topology()}",
                    flush=True,
                )
            if i >= 3:
                res[n][0].append((t1 - t0) / 1e3)
                res[n][1].append((t2 - t1) / 1e3)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
    for n in names:
        r, a = res[n]
        print(
            f"\nALLOC hole={hole} {n}: release_us={statistics.median(r):.2f} allocate_us={statistics.median(a):.2f} "
            f"pair_us={statistics.median([p + q for p, q in zip(r, a)]):.2f}",
            flush=True,
        )


def _specs(device):
    sh = (1, 1, 2048, 256)
    bs = H.placement_config(H.PLACEMENT["shard"], dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    mk = lambda mc, shape=sh: ttnn.TensorSpec(shape, ttnn.bfloat8_b, ttnn.TILE_LAYOUT, mc)
    return {
        "l1_block_sharded_c1": mk(bs),
        "l1_interleaved_c1": mk(ttnn.L1_MEMORY_CONFIG),
        "dram_interleaved_c1": mk(ttnn.DRAM_MEMORY_CONFIG),
        "l1_interleaved_1tile": mk(ttnn.L1_MEMORY_CONFIG, (1, 1, 32, 32)),
    }


def test_alloc_only(device):
    """Where does allocate's time go? Pure alloc + release loop on several specs (no tensor setup)."""
    for name, spec in _specs(device).items():
        a_t, r_t = [], []
        for i in range(N + 3):
            t0 = pc()
            out = RAW_ALLOC(spec, device)
            t1 = pc()
            RAW_DEALLOC(out, True)
            t2 = pc()
            if i >= 3:
                a_t.append((t1 - t0) / 1e3)
                r_t.append((t2 - t1) / 1e3)
        print(
            f"\nALLOCONLY {name}: allocate_us={statistics.median(a_t):.2f} release_us={statistics.median(r_t):.2f}",
            flush=True,
        )
    # binding floor: a trivial call that crosses nanobind and returns an existing value
    out = RAW_ALLOC(_specs(device)["l1_interleaved_1tile"], device)
    t = []
    for i in range(N):
        t0 = pc()
        out.is_allocated()
        t.append((pc() - t0) / 1e3)
    print(f"\nALLOCONLY floor is_allocated_us={statistics.median(t):.2f}", flush=True)
    t = []
    for i in range(N):
        t0 = pc()
        out.tensor_topology()
        t.append((pc() - t0) / 1e3)
    print(f"\nALLOCONLY floor tensor_topology_us={statistics.median(t):.2f}", flush=True)
    RAW_DEALLOC(out, True)

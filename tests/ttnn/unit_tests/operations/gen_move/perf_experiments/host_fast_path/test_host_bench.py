"""Host wall time of one call (perf_counter around the call alone), stock vs op vs fast-path variants."""
import importlib, os, statistics, sys, time
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

sys.path.insert(0, os.path.dirname(__file__))
import gen_move_fast as F  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N = int(os.environ.get("HFP_N", "40"))
WARM = 3

IMPLS = {
    "stock": lambda x: ttnn.move(x),
    "gen": lambda x: G.gen_move(x),
    "fast_key": ("fast", False, False),  # one lookup; per-call descriptor; decorated bindings
    "fast_key_raw": ("fast", False, True),  # + undecorated bindings
    "fast_desc": ("fast", True, False),  # + prebuilt descriptor patched in place, custom hash
    "fast_desc_raw": ("fast", True, True, False),  # all of it
    "fast_lean": ("fast", True, True, True),  # + key without the input MemoryConfig, inlined knob reads
}


def _call(impl, x):
    v = IMPLS[impl]
    if callable(v):
        return v(x)
    F.PREBUILT_DESC, F.RAW_BINDINGS = v[1], v[2]
    F.LEAN_KEY = v[3] if len(v) > 3 else False
    return F.gen_move(x)


@pytest.mark.parametrize("hole", ["none", "above_half", "above_full", "lowest"])
def test_host_bench(hole, device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    order = list(IMPLS)
    m0 = F.MISSES
    res = {k: [] for k in order}
    for pass_order in (order, order[::-1]):  # alternate order between passes
        for impl in pass_order:
            for i in range(N // 2 + WARM):
                x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
                ttnn.synchronize_device(device)
                t0 = time.perf_counter()
                out = _call(impl, x)
                t1 = time.perf_counter()
                ttnn.synchronize_device(device)
                if i >= WARM:
                    res[impl].append((t1 - t0) * 1e6)
                ttnn.deallocate(out)
                for k in keep:
                    ttnn.deallocate(k)
    for impl in order:
        ts = res[impl]
        print(
            f"\nHFP hole={hole} impl={impl} median_us={statistics.median(ts):.1f} "
            f"p25={statistics.quantiles(ts, n=4)[0]:.1f} p75={statistics.quantiles(ts, n=4)[2]:.1f} n={len(ts)}",
            flush=True,
        )
    print(f"\nHFP hole={hole} fast_entry_builds={F.MISSES - m0}", flush=True)

"""Domain sweep (one run): host us of one call, stock vs op vs fast_lean, on placements around c1."""
import importlib, os, statistics, sys, time
import pytest, torch, ttnn

sys.path.insert(0, os.path.dirname(__file__))
import gen_move_fast as F  # noqa: E402
from test_fast_correctness import _makers  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
N, WARM = 40, 3

CELLS = [
    ("l1_stage_chain", None),
    ("dram_interleaved_hole", None),
    ("l1_interleaved_hole", None),
    ("rm_height_sharded_hole", None),
    ("relayout_l1i_to_dram", ttnn.DRAM_MEMORY_CONFIG),
]


@pytest.mark.parametrize("cell", CELLS, ids=[c[0] for c in CELLS])
def test_domain_bench(cell, device):
    name, mc = cell
    F.PREBUILT_DESC, F.RAW_BINDINGS, F.LEAN_KEY = True, True, True
    make = _makers(device)["l1_interleaved_hole" if name.startswith("relayout") else name]
    kw = {} if mc is None else {"memory_config": mc}
    impls = {
        "stock": lambda x: ttnn.move(x, **kw),
        "gen": lambda x: G.gen_move(x, **kw),
        "fast_lean": lambda x: F.gen_move(x, **kw),
    }
    order = list(impls)
    res = {k: [] for k in order}
    plans = {}
    for po in (order, order[::-1]):
        for impl in po:
            for i in range(N // 2 + WARM):
                x, keep = make()
                ttnn.synchronize_device(device)
                t0 = time.perf_counter()
                try:
                    out = impls[impl](x)
                except Exception as e:  # noqa: BLE001  (stock may refuse a cell)
                    res[impl] = None
                    print(f"\nDOM cell={name} impl={impl} raised {type(e).__name__}: {str(e)[:120]}")
                    for k in keep:
                        ttnn.deallocate(k)
                    if x.is_allocated():
                        ttnn.deallocate(x)
                    break
                t1 = time.perf_counter()
                ttnn.synchronize_device(device)
                if impl != "stock":
                    plans[impl] = dict(G.last_plan())
                if i >= WARM:
                    res[impl].append((t1 - t0) * 1e6)
                ttnn.deallocate(out)
                for k in keep:
                    ttnn.deallocate(k)
            if res[impl] is None:
                continue
    for impl in order:
        if res[impl]:
            print(
                f"\nDOM cell={name} impl={impl} median_us={statistics.median(res[impl]):.1f} n={len(res[impl])} plan={plans.get(impl)}",
                flush=True,
            )

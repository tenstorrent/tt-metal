import ttnn, torch
from eval.golden_tests.gen_to_memory_config.feature_spec import CASES
from eval.golden_tests.gen_to_memory_config.helpers import build_memory_config, _check_grid_bounds
from ttnn.operations.gen_to_memory_config import plan_of

dev = ttnn.open_device(device_id=0)
for (m, n), (s,) in CASES.items():
    try:
        t = ttnn.from_torch(
            torch.zeros(s["shape"]),
            dtype=s["dtype"],
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=build_memory_config(s["in_memory"]),
        )
        p = plan_of(t, build_memory_config(s["out_memory"]))
        print(
            f"{m[0]}{n} {p['regime']} {str(s['dtype']).split('.')[-1]} pages={p['num_pages']} {s['in_memory']['buffer']}-{s['in_memory']['scheme']}->{s['out_memory']['buffer']}-{s['out_memory']['scheme']} mpo={p['movers_per_owner']}"
        )
        t.deallocate()
    except Exception as e:
        print(f"{m[0]}{n} ERR {e}"[:150])
ttnn.close_device(dev)

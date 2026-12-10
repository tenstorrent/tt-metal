import ttnn, torch
from eval.golden_tests.gen_to_memory_config.feature_spec import CASES
from eval.golden_tests.gen_to_memory_config.helpers import build_memory_config
from ttnn.operations.gen_to_memory_config import plan_of

dev = ttnn.open_device(device_id=0)
for n in (2162, 2163, 2177):
    s = CASES[("Qwen", n)][0]
    t = ttnn.from_torch(
        torch.randn(s["shape"]),
        dtype=s["dtype"],
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=build_memory_config(s["in_memory"]),
    )
    p = plan_of(t, build_memory_config(s["out_memory"]))
    print(
        n,
        p["regime"],
        "pages",
        p["num_pages"],
        "movers/owner",
        p["movers_per_owner"],
        "noc_plan",
        p["noc_plan"],
        "split",
        p["push_split_sixteenths"],
        "kcores",
        p["kernel_cores"],
        "nowners",
        len(p["owner_cores"]),
    )
ttnn.close_device(dev)

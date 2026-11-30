import torch, ttnn, dataclasses, importlib
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config
dev = ttnn.open_device(device_id=0, l1_small_size=0)
try:
    cases = [("flux1_1M x64", (1,1,1048576,64), 16, None, ttnn.TILE_LAYOUT, False),
             ("flux1_16k x256", (1,1,16384,256), 16, None, ttnn.TILE_LAYOUT, False),
             ("xtts505", (1,1,505,1024), 32, "L1", ttnn.TILE_LAYOUT, False),
             ("unet1024x1280t", (1,1,1024,1280), 32, (8,8), ttnn.TILE_LAYOUT, False),
             ("refiner256", (1,1,256,1536), 32, (8,8), ttnn.ROW_MAJOR_LAYOUT, True)]
    plans = {}
    for pkg in ["_gn_r13c", "groupnorm_sc_N_1_HW_C_b"]:
        pd = importlib.import_module(f"ttnn.operations.{pkg}.groupnorm_sc_N_1_HW_C_b_program_descriptor")
        for name, shape, G, mem, layout, ip in cases:
            if isinstance(mem, tuple): cfg = block_shard_memory_config(shape, mem, layout=layout, dtype=ttnn.bfloat16, device=dev)
            elif mem == "L1": cfg = ttnn.L1_MEMORY_CONFIG
            else: cfg = ttnn.DRAM_MEMORY_CONFIG
            x = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=cfg)
            C = shape[-1]
            g = ttnn.from_torch(torch.zeros((1,1,1,C)), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
            plan = pd.plan_or_raise(x, G, has_gamma=True, has_beta=True, in_place=ip, fmt=pd.formats_of(x, g, g))
            d = {f.name: getattr(plan, f.name) for f in dataclasses.fields(plan)}
            d = {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None}
            plans.setdefault(name, []).append(d)
            x.deallocate(); g.deallocate()
    for name, (a, b) in plans.items():
        diff = {k: (a.get(k), b.get(k)) for k in set(a) | set(b) if a.get(k) != b.get(k)}
        print("PLAN", name, "DIFF", diff)
        print("PLAN", name, "CUR", b)
finally:
    ttnn.close_device(dev)

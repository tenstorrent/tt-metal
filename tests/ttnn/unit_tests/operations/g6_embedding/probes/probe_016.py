import torch, ttnn
from ttnn.operations.g6_embedding import g6_embedding
from ttnn.operations.g6_embedding.g6_embedding import plan_for

device = ttnn.open_device(device_id=0)
device.enable_program_cache()
w = ttnn.from_torch(torch.randn(4096, 1344, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
prev = None
for S in (148 * 32, 74 * 32, 287 * 32, 13 * 32):
    i = ttnn.from_torch(torch.randint(0, 4096, (1, S)), dtype=ttnn.uint32, device=device)
    o = g6_embedding(i, w, layout=ttnn.TILE_LAYOUT, runtime_rows=True)
    p = plan_for(i, w, runtime_rows=True)
    key = {
        k: v
        for k, v in p.items()
        if k
        not in (
            "core_work",
            "all_cores",
            "core_roles",
            "S",
            "tensor_rows_per_image",
            "tensor_tile_rows",
            "num_units",
            "units_per_core",
        )
    }
    if prev:
        print("CASE diff", {k: (prev[k], key[k]) for k in key if str(prev[k]) != str(key[k])})
    prev = key
    print("CASE S", S, "entries", device.num_program_cache_entries())
ttnn.close_device(device)

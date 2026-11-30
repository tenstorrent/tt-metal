import time, torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b

dev = ttnn.open_device(device_id=0)
try:
    shape, G = (28, 1, 6360, 768), 32
    t0 = time.time()
    x = torch.randn(shape).bfloat16()
    g = torch.randn(1, 1, 1, 768)
    t1 = time.time()
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    t2 = time.time()
    tg = ttnn.from_torch(g, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    for i in range(2):
        t3 = time.time()
        out = groupnorm_sc_N_1_HW_C_b(tx, G, gamma=tg, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.synchronize_device(dev)
        t4 = time.time()
        print(f"TIMING op call #{i}: {t4-t3:.2f}s", flush=True)
    t5 = time.time()
    o = ttnn.to_torch(out)
    t6 = time.time()
    t7 = time.time()
    ref = torch.nn.functional.group_norm(x.float().permute(0, 3, 1, 2), G, eps=1e-5)
    t8 = time.time()
    print(
        f"TIMING randn {t1-t0:.2f}s from_torch(bf8b) {t2-t1:.2f}s to_torch {t6-t5:.2f}s torch_ref {t8-t7:.2f}s",
        flush=True,
    )
finally:
    ttnn.close_device(dev)

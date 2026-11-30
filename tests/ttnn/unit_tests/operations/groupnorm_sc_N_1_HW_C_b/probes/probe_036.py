import torch, ttnn, time
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import groupnorm_sc_N_1_HW_C_b, validate
import importlib

PD = importlib.import_module("ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor")
dev = ttnn.open_device(device_id=0)
v = ttnn.get_memory_view(dev, ttnn.BufferType.L1)
print("L1 banks", v.num_banks, "bytes/bank", v.total_bytes_per_bank, "budget", PD.l1_cb_budget(dev))
for shape in [(1, 1, 505, 1024), (1, 1, 1024, 1024), (1, 1, 4096, 320)]:
    x = ttnn.from_torch(
        torch.randn(shape).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    for cfg in (None, ttnn.L1_MEMORY_CONFIG):
        p = validate(x, 32, memory_config=cfg)
        print(
            shape,
            "out",
            "L1" if cfg else "DRAM",
            "budget",
            p.l1_budget,
            "fp",
            p.footprint,
            "K",
            p.K_alloc,
            "B",
            p.B_max,
            "T",
            p.T,
            "gx",
            p.gx,
            "cores",
            len(p.work),
            "outw",
            p.out_writer_chunks,
        )
# Mochi 28 frames, L1 out: expect a buffer OOM from the allocation, not NotImplementedError
x = ttnn.from_torch(
    torch.randn((28, 1, 6360, 768)).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev
)
try:
    groupnorm_sc_N_1_HW_C_b(x, 32, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("mochi28 L1 out ran?!")
except Exception as e:
    from eval.oom import is_buffer_oom

    print("mochi28:", type(e).__name__, "buffer_oom=", is_buffer_oom(e), str(e).splitlines()[0][:200])
ttnn.close_device(dev)

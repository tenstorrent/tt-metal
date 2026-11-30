import torch, ttnn
from ttnn.operations.groupnorm_sc_N_1_HW_C_b import validate
import importlib

PD = importlib.import_module("ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor")
dev = ttnn.open_device(device_id=0)
print("banks", ttnn.get_memory_view(dev, ttnn.BufferType.L1).num_banks, "raw budget", PD.l1_cb_budget(dev))
for S in (505, 4096):
    x = ttnn.from_torch(
        torch.randn((1, 1, S, 1024)).bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    g = ttnn.from_torch(
        torch.randn((1, 1, 1, 1024)).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
    )
    b = ttnn.from_torch(
        torch.randn((1, 1, 1, 1024)).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
    )
    in_bank = PD.l1_interleaved_bank_bytes(dev, (S + 31) // 32 * 32, 2048)
    for cfg in (None, ttnn.L1_MEMORY_CONFIG):
        p = validate(x, 32, gamma=g, beta=b, memory_config=cfg)
        print(
            f"S={S} out={'L1' if cfg else 'DRAM'} in_bank={in_bank} budget={p.l1_budget} footprint={p.footprint} K={p.K_alloc} B={p.B_max} T={p.T} W={p.W} h={p.h} gx={p.gx} cpi={p.cpi} cores={len(p.work)} outw={p.out_writer_chunks} stream={p.stream}"
        )
    del x
ttnn.close_device(dev)

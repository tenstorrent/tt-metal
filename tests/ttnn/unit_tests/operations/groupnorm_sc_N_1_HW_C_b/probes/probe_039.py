import torch, ttnn
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import shard_memory_config
from ttnn.operations.groupnorm_sc_N_1_HW_C_b.groupnorm_sc_N_1_HW_C_b_program_descriptor import plan_or_raise, formats_of

device = ttnn.open_device(device_id=0)
try:
    for inputs, layout, ip in [
        (((1, 1, 122880, 32), 8, (5, 4), "HS"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 122880, 32), 8, (5, 4), "HS"), ttnn.ROW_MAJOR_LAYOUT, False),
        (((1, 1, 122880, 32), 8, (5, 4), "HS"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 131072, 32), 8, (8, 8), "HS"), ttnn.ROW_MAJOR_LAYOUT, True),
        (((1, 1, 131072, 32), 8, (8, 8), "HS"), ttnn.ROW_MAJOR_LAYOUT, False),
        (((1, 1, 4096, 1024), 32, (8, 4), "HS"), ttnn.ROW_MAJOR_LAYOUT, False),
        (((1, 1, 4096, 1024), 32, (8, 4), "HS"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 480, 512), 16, (5, 4), "COL"), ttnn.TILE_LAYOUT, False),
        (((1, 1, 480, 256), 16, (5, 4), "COL"), ttnn.ROW_MAJOR_LAYOUT, True),
    ]:
        cfg = shard_memory_config(inputs, layout=layout, dtype=ttnn.bfloat16, device=device)
        x = ttnn.from_torch(
            torch.zeros(inputs[0], dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=layout,
            device=device,
            memory_config=cfg,
        )
        g = ttnn.from_torch(
            torch.zeros((1, 1, 1, inputs[0][-1]), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        p = plan_or_raise(x, inputs[1], has_gamma=True, has_beta=True, in_place=ip, fmt=formats_of(x, g, g))
        sh = cfg.shard_spec.shape
        print(
            f"PLAN {inputs[0]} {inputs[3]}{inputs[2]} {'RM' if layout==ttnn.ROW_MAJOR_LAYOUT else 'TILE'} ip={ip} shard={sh[0]}x{sh[1]} gx={p.gx} cpi={p.cpi} R={p.R} W={p.W} h={p.h} T={p.T} B={p.B_max} K={p.K_alloc} ops={p.ops_path} ring_pages={p.ring_pages} footprint={p.footprint} budget={p.l1_budget} margin={p.l1_budget-p.footprint} mcast_rm={p.mcast_row_major}"
        )
        x.deallocate()
        g.deallocate()
finally:
    ttnn.close_device(device)

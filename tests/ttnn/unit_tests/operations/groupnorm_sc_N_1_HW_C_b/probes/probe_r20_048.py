# Refinement 20: find the native sharded group_norm call convention on WH (for the PERF FOCUS bench).
import torch, ttnn
from models.common.utility_functions import comp_pcc
from eval.golden_tests.groupnorm_sc_N_1_HW_C_b.helpers import block_shard_memory_config

device = ttnn.open_device(device_id=0)
BF16, TILE, RM = ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
try:
    for name, shape, G, grid, layout, ip in [
        ("unet_rm_ip_1024x1280", (1, 1, 1024, 1280), 32, (8, 8), RM, True),
        ("unet_tile_1024x1280", (1, 1, 1024, 1280), 32, (8, 8), TILE, False),
        ("unet_tile_4096x640_4x8", (1, 1, 4096, 640), 32, (4, 8), TILE, False),
    ]:
        N, _, HW, C = shape
        gx, gy = grid
        torch.manual_seed(0)
        x = torch.randn(shape).bfloat16()
        gamma = torch.randn(C).bfloat16()
        beta = torch.randn(C).bfloat16()
        ref = (
            torch.nn.functional.group_norm(
                x.float().squeeze(1).permute(0, 2, 1), G, weight=gamma.float(), bias=beta.float(), eps=1e-5
            )
            .permute(0, 2, 1)
            .unsqueeze(1)
        )
        for across in (gx, gy):
            print(f"CASE {name} num_cores_across_channel={across}")
            try:
                mem = block_shard_memory_config(shape, grid, layout=layout, dtype=BF16, device=device)
                tx = ttnn.from_torch(x, dtype=BF16, layout=layout, device=device, memory_config=mem)
                mask = ttnn.from_torch(
                    ttnn.create_group_norm_input_mask(C, G, across),
                    dtype=ttnn.DataType.BFLOAT8_B,
                    layout=TILE,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                tg = ttnn.from_torch(
                    ttnn.create_group_norm_weight_bias_rm(gamma.float(), C, across),
                    dtype=BF16,
                    layout=RM,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                tb = ttnn.from_torch(
                    ttnn.create_group_norm_weight_bias_rm(beta.float(), C, across),
                    dtype=BF16,
                    layout=RM,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                out = ttnn.group_norm(
                    tx,
                    num_groups=G,
                    input_mask=mask,
                    weight=tg,
                    bias=tb,
                    epsilon=1e-5,
                    memory_config=mem,
                    core_grid=ttnn.CoreGrid(y=gy, x=gx),
                    inplace=ip,
                    output_layout=layout,
                )
                o = ttnn.to_torch(out).float()
                _, pcc = comp_pcc(ref, o)
                print(f"NATIVE RAN pcc={pcc:.5f}")
            except Exception as e:
                msg = [l for l in str(e).splitlines() if l.strip() and "---" not in l]
                print("NATIVE FAILED:", type(e).__name__, " | ".join(msg)[:300])
finally:
    ttnn.close_device(device)

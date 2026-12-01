import torch, ttnn, traceback

device = ttnn.open_device(device_id=0)
B8, BF16, TILE, RM, DRAM = (
    ttnn.bfloat8_b,
    ttnn.bfloat16,
    ttnn.TILE_LAYOUT,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.DRAM_MEMORY_CONFIG,
)
try:
    for shape, G in [((2, 1, 1024, 2080), 1), ((2, 1, 1024, 2080), 4), ((2, 1, 4096, 2112), 1)]:
        N, _, HW, C = shape
        torch.manual_seed(0)
        x = torch.randn(shape).bfloat16()
        gamma = torch.randn(C).bfloat16()
        beta = torch.randn(C).bfloat16()
        for welford in (False, True):
            print(f"CASE shape={shape} G={G} welford={welford}")
            try:
                grid = ttnn.determine_expected_group_norm_dram_grid_size(
                    device=device, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
                )
                print("  grid", grid)
                [tg, tb], mask = ttnn.dram_group_norm_params_from_torch(
                    [gamma, beta], C, G, device, core_grid=grid, return_mask=True
                )
                tx = ttnn.from_torch(x, dtype=B8, layout=TILE, device=device, memory_config=DRAM)
                out = ttnn.group_norm(
                    tx,
                    num_groups=G,
                    epsilon=1e-5,
                    input_mask=mask,
                    weight=tg,
                    bias=tb,
                    memory_config=DRAM,
                    inplace=False,
                    use_welford=welford,
                )
                o = ttnn.to_torch(out).float()
                xq = ttnn.to_torch(tx).float()
                ref = (
                    torch.nn.functional.group_norm(
                        xq.squeeze(1).permute(0, 2, 1), G, weight=gamma.float(), bias=beta.float(), eps=1e-5
                    )
                    .permute(0, 2, 1)
                    .unsqueeze(1)
                )
                d = o - ref
                print(
                    f"NATIVE RAN: rel_rms={(d.pow(2).mean().sqrt()/ref.std()).item():.5f} max={d.abs().max().item():.4f} nan={torch.isnan(o).any().item()}"
                )
            except Exception as e:
                msg = str(e).splitlines()
                print("NATIVE FAILED:", type(e).__name__, " | ".join(l for l in msg if l.strip())[:600])
finally:
    ttnn.close_device(device)

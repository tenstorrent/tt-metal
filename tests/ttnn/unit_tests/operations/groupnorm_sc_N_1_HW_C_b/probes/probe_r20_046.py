# Refinement 20: native ttnn.group_norm on WH for the golden cell our planner refuses on WH:
# (1,1,16384,1152) G=32, FLOAT32 TILE DRAM interleaved input -> L1 interleaved output (same with bf16 as a control).
import torch, ttnn

device = ttnn.open_device(device_id=0)
F32, BF16, TILE, RM, DRAM, L1 = (
    ttnn.float32,
    ttnn.bfloat16,
    ttnn.TILE_LAYOUT,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.L1_MEMORY_CONFIG,
)
try:
    shape, G = (1, 1, 16384, 1152), 32
    N, _, HW, C = shape
    torch.manual_seed(0)
    x = torch.randn(shape)
    gamma, beta = torch.randn(C), torch.randn(C)
    for dt in (F32, BF16):
        for affine in (True, False):
            for welford in (False, True):
                print(f"CASE dtype={dt} affine={affine} welford={welford} out=L1_INTERLEAVED")
                try:
                    grid = ttnn.determine_expected_group_norm_dram_grid_size(
                        device=device, num_channels=C, num_groups=G, input_nhw=N * HW, num_batches=N
                    )
                    [tg, tb], mask = ttnn.dram_group_norm_params_from_torch(
                        [gamma.bfloat16(), beta.bfloat16()], C, G, device, core_grid=grid, return_mask=True
                    )
                    tx = ttnn.from_torch(x, dtype=dt, layout=TILE, device=device, memory_config=DRAM)
                    kw = dict(weight=tg, bias=tb) if affine else {}
                    out = ttnn.group_norm(
                        tx,
                        num_groups=G,
                        epsilon=1e-5,
                        input_mask=mask,
                        memory_config=L1,
                        inplace=False,
                        use_welford=welford,
                        **kw,
                    )
                    o = ttnn.to_torch(out).float()
                    ref = (
                        torch.nn.functional.group_norm(
                            ttnn.to_torch(tx).float().squeeze(1).permute(0, 2, 1),
                            G,
                            weight=gamma.bfloat16().float() if affine else None,
                            bias=beta.bfloat16().float() if affine else None,
                            eps=1e-5,
                        )
                        .permute(0, 2, 1)
                        .unsqueeze(1)
                    )
                    print(f"NATIVE RAN: rel_rms={((o - ref).pow(2).mean().sqrt() / ref.std()).item():.5f}")
                    out.deallocate()
                except Exception as e:
                    msg = [l for l in str(e).splitlines() if l.strip() and "---" not in l]
                    print("NATIVE FAILED:", type(e).__name__, " | ".join(msg)[:400])
finally:
    ttnn.close_device(device)

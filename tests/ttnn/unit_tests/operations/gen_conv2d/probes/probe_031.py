import torch, ttnn
from ttnn.operations.gen_conv2d import gen_conv2d

dev = ttnn.open_device(device_id=0, l1_small_size=16384)


def pcc(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


cases = [
    # N,H,W,Ci,Co,k,s,p,dtype,pad_mode,placement
    (2, 56, 56, 64, 64, 3, 1, 1, ttnn.bfloat16, "zeros", "dram"),
    (1, 7, 7, 256, 128, 3, 1, 1, ttnn.bfloat16, "zeros", "dram"),
    (4, 14, 14, 128, 64, 3, 2, 1, ttnn.bfloat8_b, "zeros", "dram"),
    (2, 24, 40, 32, 64, 3, 1, 1, ttnn.bfloat16, "replicate", "dram"),
    (1, 30, 30, 64, 96, 3, 1, 2, ttnn.bfloat16, "zeros", "dram"),
    (2, 15, 15, 32, 64, 2, 1, 1, ttnn.bfloat16, "zeros", "dram"),
    (2, 28, 28, 64, 64, 3, 1, 1, ttnn.bfloat16, "zeros", "height"),
]
for N, H, W, Ci, Co, k, s, p, dt, pm, pl in cases:
    torch.manual_seed(0)
    x = torch.randn(N, H, W, Ci)
    w = torch.randn(Co, Ci, k, k) * 0.1
    b = torch.randn(1, 1, 1, Co)
    xr = x
    if pm == "replicate":
        ref = torch.nn.functional.conv2d(
            torch.nn.functional.pad(x.permute(0, 3, 1, 2), (p, p, p, p), mode="replicate"), w, b.reshape(-1)
        ).permute(0, 2, 3, 1)
    else:
        ref = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w, b.reshape(-1), stride=s, padding=p).permute(
            0, 2, 3, 1
        )
    Ho, Wo = ref.shape[1], ref.shape[2]
    t = ttnn.from_torch(
        x.reshape(1, 1, N * H * W, Ci), dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    if pl == "height":
        mc = ttnn.create_sharded_memory_config(
            (1, 1, N * H * W, Ci),
            core_grid=ttnn.CoreGrid(y=7, x=7),
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=False,
        )
        t = ttnn.to_memory_config(t, mc)
    cc = ttnn.Conv2dConfig(
        weights_dtype=ttnn.bfloat16,
        output_layout=ttnn.TILE_LAYOUT,
        padding_mode=ttnn.PaddingMode.Replicate if pm == "replicate" else ttnn.PaddingMode.Zeros,
    )
    try:
        o = gen_conv2d(
            input_tensor=t,
            weight_tensor=ttnn.from_torch(w, ttnn.bfloat16),
            bias_tensor=ttnn.from_torch(b, ttnn.bfloat16),
            device=dev,
            in_channels=Ci,
            out_channels=Co,
            batch_size=N,
            input_height=H,
            input_width=W,
            kernel_size=(k, k),
            stride=(s, s),
            padding=(p, p),
            conv_config=cc,
            dtype=dt,
        )
        shp = list(o.shape)
        got = ttnn.to_torch(o).float().reshape(N, Ho, Wo, Co)
        print(f"CASE {N,H,W,Ci,Co,k,s,p,dt,pm,pl} shape={shp} pcc={pcc(got,ref):.5f}")
    except Exception as e:
        print(f"CASE {N,H,W,Ci,Co,k,s,p,dt,pm,pl} Error {e}")
ttnn.close_device(dev)

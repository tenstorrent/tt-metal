import torch, ttnn
device = ttnn.open_device(device_id=0)
try:
    src = torch.randn(1,128,1024).to(torch.bfloat16)
    x = ttnn.from_torch(src, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    for f in ["exp_list", "exp_nchw"]:
        try:
            if f=="exp_list":
                v = ttnn.experimental.view(x, [1,64,1024])
            else:
                v = ttnn.experimental.view(x, 1,1,64,1024)
            print(f, v.shape, v.padded_shape, v.buffer_address()==x.buffer_address(), v.memory_config())
            print(torch.equal(ttnn.to_torch(v).flatten(), src.flatten()[:64*1024]))
        except Exception as e:
            print(f, "ERR", str(e)[:300])
    r = torch.rand(40, dtype=torch.bfloat16)
    t = ttnn.from_torch(r, layout=ttnn.TILE_LAYOUT, device=device)
    print("rank1", t.shape, t.padded_shape)
finally:
    ttnn.close_device(device)

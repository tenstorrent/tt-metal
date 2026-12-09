# Black-box behavior of stock ttnn.repeat: identity / views / empty / memory_config
import torch, ttnn

device = ttnn.open_device(device_id=0)
try:

    def info(tag, x, y):
        print(
            "PROBE",
            tag,
            "shape",
            list(y.shape),
            "padded",
            list(y.padded_shape),
            "same_addr",
            x.buffer_address() == y.buffer_address() if 0 not in list(y.shape) else None,
            "is_same_obj",
            x is y,
            "mc",
            y.memory_config(),
            "dtype",
            y.dtype,
            "layout",
            y.layout,
        )

    for layout in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        t = torch.randn(1, 1, 32, 32).to(torch.bfloat16)
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device)
        info(f"{layout} ones4", x, ttnn.repeat(x, [1, 1, 1, 1]))
        info(f"{layout} ones5", x, ttnn.repeat(x, [1, 1, 1, 1, 1]))
        info(f"{layout} ones1", x, ttnn.repeat(x, [1]))
        info(f"{layout} zero", x, ttnn.repeat(x, [1, 0, 1, 1]))
        info(f"{layout} ones4_L1", x, ttnn.repeat(x, [1, 1, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG))
        info(f"{layout} rep2_L1", x, ttnn.repeat(x, [1, 2, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG))
        xl = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        info(f"{layout} L1in zero", xl, ttnn.repeat(xl, [1, 0, 1, 1]))
        info(f"{layout} L1in ones", xl, ttnn.repeat(xl, [1, 1, 1, 1]))
    t = torch.randn(1, 1, 30, 30).to(torch.bfloat16)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    info("tile30 ones", x, ttnn.repeat(x, [1, 1, 1, 1]))
    info("tile30 rep", x, ttnn.repeat(x, [1, 2, 1, 2]))
    t = torch.arange(6).reshape(2, 3).to(torch.bfloat16)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    info("rm23 ones", x, ttnn.repeat(x, ttnn.Shape([1, 1])))
    info("rm23 ones3", x, ttnn.repeat(x, ttnn.Shape([1, 1, 1])))
    t = torch.arange(1).to(torch.bfloat16)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    info("rm1 ones", x, ttnn.repeat(x, ttnn.Shape([1])))
    info("rm1 2048", x, ttnn.repeat(x, ttnn.Shape([2048])))
    t = torch.randn(1, 1, 64, 64).to(torch.bfloat16)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    s = ttnn.to_memory_config(
        x,
        ttnn.create_sharded_memory_config(
            (32, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
        ),
    )
    try:
        info("hs rep", s, ttnn.repeat(s, [1, 1, 2, 1]))
        info("hs ones", s, ttnn.repeat(s, [1, 1, 1, 1]))
    except Exception as e:
        print("PROBE sharded err", str(e)[:200])
finally:
    ttnn.close_device(device)
